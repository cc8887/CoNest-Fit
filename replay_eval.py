#!/usr/bin/env python3
"""Closed-loop video replay evaluator for CoNest Fit (runs on MaixCAM2 real NPU or desktop).

Usage on MaixCAM2 (real AX630C YOLO11-Pose + FaceRecognizer + real OpenBMB MiniCPM-V-4.7-35B-A3B):
  python3 replay_eval.py --video /tmp/gym_multiperson_session.mp4 \
      --target-face /tmp/target_person_a_face.jpg \
      --backend maix --output /tmp/replay_report.json

Supports any local MP4 workout video (including YouTube Shorts / gym clips) decoded via cv2 or ffmpeg.
Never prints or writes API keys into logs or JSON reports.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from exercise_catalog import DEFAULT_CATALOG_PATH, ExerciseCatalog  # noqa: E402
from pose_tracker import (  # noqa: E402
    DEFAULT_CAMERA_HEIGHT,
    DEFAULT_CAMERA_WIDTH,
    MaixFaceAdapter,
    MaixPoseAdapter,
    TargetPersonTracker,
)
from workout_engine import (  # noqa: E402
    DEFAULT_MAP_KEY_FILE,
    OpenBmbVisionClassifier,
    WorkoutMonitorEngine,
    resolve_map_api_key,
)
from workout_log import WorkoutLogStore  # noqa: E402


def iter_video_frames(
    video_path: Path,
    *,
    width: int = DEFAULT_CAMERA_WIDTH,
    height: int = DEFAULT_CAMERA_HEIGHT,
    sample_fps: float = 5.0,
):
    """Yield `(video_ts_sec, rgb_bytes, width, height)` using cv2 if available else ffmpeg pipe."""
    try:
        import cv2  # type: ignore

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"cv2 cannot open {video_path}")
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
        step = max(1, int(round(src_fps / max(0.5, sample_fps))))
        idx = 0
        try:
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                if idx % step == 0:
                    ts = idx / src_fps
                    if bgr.shape[1] != width or bgr.shape[0] != height:
                        bgr = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_LINEAR)
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    yield ts, rgb.tobytes(), width, height
                idx += 1
        finally:
            cap.release()
        return
    except ImportError:
        pass

    ffmpeg = os.environ.get("FFMPEG_BIN", "").strip() or shutil.which("ffmpeg") or "ffmpeg"
    cmd = [
        ffmpeg, "-v", "error", "-i", str(video_path),
        "-vf", f"fps={sample_fps},scale={width}:{height}:force_original_aspect_ratio=decrease,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ]
    frame_bytes = width * height * 3
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    idx = 0
    try:
        assert proc.stdout is not None
        while True:
            chunk = proc.stdout.read(frame_bytes)
            if len(chunk) < frame_bytes:
                break
            yield idx / sample_fps, chunk, width, height
            idx += 1
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def run_maix_replay(
    video_path: Path,
    *,
    target_face_path: Path | None = None,
    width: int = DEFAULT_CAMERA_WIDTH,
    height: int = DEFAULT_CAMERA_HEIGHT,
    sample_fps: float = 5.0,
    require_face_lock: bool = True,
    pose_model: str = "/root/models/yolo11s_pose.mud",
    face_interval_locked: float = 2.5,
    use_scout_gate: bool = False,
    min_active_sec: float = 3.0,
    rest_confirm_sec: float = 8.0,
    min_set_duration_sec: float = 12.0,
    output_path: Path | None = None,
) -> dict:
    catalog = ExerciseCatalog.load(DEFAULT_CATALOG_PATH)
    api_key = resolve_map_api_key(key_file=DEFAULT_MAP_KEY_FILE)
    if not api_key:
        raise RuntimeError("Missing VLM API key in VLM_API_KEY / MAP_API_KEY or /var/lib/conest-cam/map.key")
    classifier = OpenBmbVisionClassifier.from_env(api_key)

    pose_adapter = MaixPoseAdapter(model_path=pose_model)
    face_adapter = None
    enrolled_ok = False
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        if require_face_lock or target_face_path is not None:
            face_adapter = MaixFaceAdapter(faces_path=tmp_dir / "replay_faces.bin", compare_th=0.62)
            face_adapter.clear_enrolled()
            if target_face_path is not None:
                im = Image.open(target_face_path).convert("RGB")
                im = ImageOps.pad(im, (width, height), color=(0, 0, 0))
                enrolled_ok = face_adapter.enroll_rgb(im.tobytes(), width, height, label="target")

        tracker = TargetPersonTracker(
            require_face_lock=require_face_lock,
            face_match_th=0.62,
            reacquire_grace_sec=35.0,
        )
        store = WorkoutLogStore(tmp_dir / "replay_log.json")
        engine = WorkoutMonitorEngine(
            catalog,
            classifier,
            min_active_sec=min_active_sec,
            rest_confirm_sec=rest_confirm_sec,
            min_set_duration_sec=min_set_duration_sec,
            use_scout_gate=use_scout_gate,
            on_set_completed=store.record_set,
        )

        t_wall0 = time.monotonic()
        frames_processed = 0
        pose_ms_total = 0.0
        face_ms_total = 0.0
        face_runs = 0
        target_locked_frames = 0
        bystander_frames = 0
        last_face_ts = -10.0
        last_progress_ts = 0.0
        timeline_samples: list[dict] = []

        for vts, rgb, w, h in iter_video_frames(video_path, width=width, height=height, sample_fps=sample_fps):
            frames_processed += 1
            tp0 = time.monotonic()
            poses = pose_adapter.detect_rgb(rgb, w, h)
            pose_ms_total += (time.monotonic() - tp0) * 1000.0

            faces = None
            face_gap = face_interval_locked if tracker.target_track_id is not None else 0.8
            if face_adapter is not None and enrolled_ok and (vts - last_face_ts) >= face_gap:
                tf0 = time.monotonic()
                faces = face_adapter.recognize_rgb(rgb, w, h)
                face_ms_total += (time.monotonic() - tf0) * 1000.0
                face_runs += 1
                last_face_ts = vts

            snap = tracker.update(
                vts,
                poses,
                faces,
                frame_width=w,
                frame_height=h,
                rgb=rgb,
                has_enrolled_target=enrolled_ok,
            )
            if snap.target is not None:
                target_locked_frames += 1
            if snap.bystander_count > 0:
                bystander_frames += 1

            engine.step(snap, rgb=rgb, frame_width=w, frame_height=h, run_live_vlm=False, wall_clock_base=1_700_000_000.0)
            if vts - last_progress_ts >= 300.0:
                last_progress_ts = vts
                print(
                    f"[progress] video_t={int(vts//60):02d}:{int(vts%60):02d} ({vts:.0f}s) "
                    f"frames={frames_processed} sets={len(engine.completed_sets)} vlm={engine.vlm_calls} "
                    f"wall={time.monotonic()-t_wall0:.0f}s",
                    file=sys.stderr,
                    flush=True,
                )
            if frames_processed % max(1, int(round(sample_fps * 2))) == 0:
                st = engine.status(vts)
                timeline_samples.append({
                    "t": round(vts, 1),
                    "lock": snap.status,
                    "targetCx": round(snap.target.center[0], 1) if snap.target else None,
                    "bystanders": snap.bystander_count,
                    "state": st.state,
                    "active": st.kinematic_active,
                    "vel": st.limb_velocity,
                    "exc": st.body_excursion,
                    "posture": st.posture_regime,
                })

        engine.flush(wall_clock_base=1_700_000_000.0)
        summary = store.current_summary()
        elapsed_wall = round(time.monotonic() - t_wall0, 2)

        report = {
            "video": str(video_path.name),
            "backend": "maixcam2_npu",
            "resolution": f"{width}x{height}",
            "poseModel": pose_adapter.model_path,
            "faceEnrolled": enrolled_ok,
            "requireFaceLock": require_face_lock,
            "framesProcessed": frames_processed,
            "avgPoseMs": round(pose_ms_total / max(1, frames_processed), 1),
            "avgFaceMs": round(face_ms_total / max(1, face_runs), 1) if face_runs else 0.0,
            "targetLockedFrames": target_locked_frames,
            "bystanderFrames": bystander_frames,
            "jumpGateTriggers": engine.jump_gate_triggers,
            "vlmCalls": engine.vlm_calls,
            "lastRejectedReason": engine.last_rejected_reason,
            "elapsedWallSec": elapsed_wall,
            "summary": summary,
            "timeline": timeline_samples,
        }
        if output_path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--target-face", type=Path, default=None)
    parser.add_argument("--width", type=int, default=DEFAULT_CAMERA_WIDTH)
    parser.add_argument("--height", type=int, default=DEFAULT_CAMERA_HEIGHT)
    parser.add_argument("--fps", type=float, default=5.0)
    parser.add_argument("--no-face-lock", action="store_true")
    parser.add_argument("--pose-model", default="/root/models/yolo11s_pose.mud")
    parser.add_argument("--face-interval-locked", type=float, default=2.5)
    parser.add_argument("--use-scout-gate", action="store_true")
    parser.add_argument("--min-active", type=float, default=3.0)
    parser.add_argument("--rest-confirm", type=float, default=8.0)
    parser.add_argument("--min-set", type=float, default=12.0)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    report = run_maix_replay(
        args.video,
        target_face_path=args.target_face,
        width=args.width,
        height=args.height,
        sample_fps=args.fps,
        require_face_lock=not args.no_face_lock,
        pose_model=args.pose_model,
        face_interval_locked=args.face_interval_locked,
        use_scout_gate=args.use_scout_gate,
        min_active_sec=args.min_active,
        rest_confirm_sec=args.rest_confirm,
        min_set_duration_sec=args.min_set,
        output_path=args.output,
    )
    print(json.dumps({
        "video": report["video"],
        "resolution": report["resolution"],
        "faceEnrolled": report["faceEnrolled"],
        "frames": report["framesProcessed"],
        "avgPoseMs": report["avgPoseMs"],
        "avgFaceMs": report["avgFaceMs"],
        "targetLockedFrames": report["targetLockedFrames"],
        "bystanderFrames": report["bystanderFrames"],
        "jumpGateTriggers": report["jumpGateTriggers"],
        "vlmCalls": report["vlmCalls"],
        "totalSets": report["summary"]["totalSets"],
        "exercises": [
            {
                "id": e["exerciseId"],
                "nameZh": e["nameZh"],
                "setsCount": e["setsCount"],
                "totalWorkSec": e["totalWorkSec"],
                "avgRestSec": e["avgRestSec"],
                "sets": e["sets"],
            }
            for e in report["summary"]["exercises"]
        ],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
