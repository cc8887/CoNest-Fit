#!/usr/bin/env python3
"""CoNest Fit — Pure-Vision Multi-Person Gym Workout Monitor for MaixCAM2 (1280x720).

Standalone MaixApp (`id: conest_fit`):
  - Zero voice interaction; pure vision monitoring on MaixCAM2 AX630C NPU.
  - Co-resident `YOLO11-Pose` + `FaceRecognizer` driven from native MaixCAM2 1280x720 RGB888
    camera frames so far-field gym equipment stays crisp for VLM crops while locking onto the
    enrolled target person and rejecting bystanders.
  - Edge Pose kinematics drives real-time exercising vs resting segmentation, set
    timing, and inter-set rest tracking; OpenBMB vision model (`MiniCPM-V-4.7-35B-A3B`)
    verifies exercising status on target-highlighted frames and converges every set
    to the canonical `one-more-rep` exercise library.
  - Persists per-exercise set counts & timestamps locally (`/var/lib/conest-cam/fitness_log.json`),
    serves a LAN rhythm dashboard (`http://<CAM_IP>:8091/`), and pushes compact structured
    events (`POST /lan/events`) to CoNest without ever sending raw video frames.
"""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from exercise_catalog import DEFAULT_CATALOG_PATH, ExerciseCatalog  # noqa: E402
from fitness_ui import FitnessPanel, FitViewState  # noqa: E402
from pose_tracker import (  # noqa: E402
    DEFAULT_CAMERA_HEIGHT,
    DEFAULT_CAMERA_WIDTH,
    DEFAULT_FACES_PATH,
    MaixFaceAdapter,
    MaixPoseAdapter,
    TargetPersonTracker,
)
from workout_engine import (  # noqa: E402
    CompletedSet,
    DEFAULT_MAP_KEY_FILE,
    OpenBmbVisionClassifier,
    VisionClassification,
    WorkoutMonitorEngine,
    resolve_map_api_key,
)
from workout_log import (  # noqa: E402
    CoNestEventPusher,
    DEFAULT_ADMIN_PORT,
    DEFAULT_LOG_PATH,
    FitnessDashboardServer,
    WorkoutLogStore,
    to_conest_workout_set_event,
)

OTA_ROOT = Path(os.environ.get("MODELBEST_ROOT", "/maixapp/modelbest"))
BUSY_FILE = Path(os.environ.get("MODELBEST_BUSY_FILE", str(OTA_ROOT / "run" / "busy")))


def _escape_launcher() -> bool:
    try:
        cgroup = Path("/proc/self/cgroup").read_text(encoding="utf-8", errors="ignore")
        if "launcher.service" not in cgroup:
            return False
        Path("/sys/fs/cgroup/cgroup.procs").write_text(str(os.getpid()), encoding="utf-8")
    except OSError:
        return False
    try:
        os.setsid()
    except OSError:
        pass
    try:
        subprocess.run(
            ["pkill", "-9", "-f", "launcher_daemon"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=2,
        )
    except (OSError, subprocess.TimeoutExpired):
        pass
    time.sleep(0.35)
    return True


def _restore_launcher() -> None:
    try:
        subprocess.Popen(
            ["systemctl", "start", "launcher.service"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except OSError:
        pass


def _write_busy() -> None:
    if not (OTA_ROOT.is_dir() or BUSY_FILE.parent.is_dir()):
        return
    try:
        BUSY_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = BUSY_FILE.with_name(f"{BUSY_FILE.name}.{os.getpid()}")
        tmp.write_text(str(os.getpid()), encoding="utf-8")
        os.replace(str(tmp), str(BUSY_FILE))
    except OSError:
        pass


def _release_busy() -> None:
    try:
        if BUSY_FILE.is_file() and BUSY_FILE.read_text(encoding="utf-8").strip() == str(os.getpid()):
            BUSY_FILE.unlink()
    except OSError:
        pass


class AsyncVisionClassifier:
    """Wraps OpenBmbVisionClassifier so live board UI/Pose loop never blocks on HTTPS."""

    def __init__(self, inner: OpenBmbVisionClassifier):
        self._inner = inner
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fit-vlm")
        self._pending: Future | None = None

    @property
    def busy(self) -> bool:
        return self._pending is not None and not self._pending.done()

    def submit_classify(self, fn, on_done) -> bool:
        if self.busy:
            return False

        def _run():
            try:
                res = fn()
                on_done(res, None)
            except Exception as exc:
                on_done(None, exc)

        self._pending = self._pool.submit(_run)
        return True

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False)


def run_board() -> None:
    from maix import app, camera, display, image, touchscreen  # type: ignore

    escaped = _escape_launcher()
    _write_busy()
    stop_flag = False

    def _on_sig(_sig, _frame):
        nonlocal stop_flag
        stop_flag = True

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)

    catalog = ExerciseCatalog.load(DEFAULT_CATALOG_PATH)
    store = WorkoutLogStore(DEFAULT_LOG_PATH)
    pusher = CoNestEventPusher.auto()
    panel = FitnessPanel()
    view = FitViewState(conest_online=pusher.configured, summary=store.current_summary())

    api_key = resolve_map_api_key(key_file=DEFAULT_MAP_KEY_FILE)
    vlm = OpenBmbVisionClassifier.from_env(api_key) if api_key else None
    async_vlm = AsyncVisionClassifier(vlm) if vlm else None

    pose_adapter = MaixPoseAdapter()
    face_adapter = MaixFaceAdapter(faces_path=DEFAULT_FACES_PATH)
    tracker = TargetPersonTracker(require_face_lock=True)

    lock = threading.Lock()
    state_snapshot: dict = {"state": "idle", "stateLabel": "待机观察", "targetStatus": "unenrolled"}

    def _on_set_completed(completed: CompletedSet) -> None:
        row = store.record_set(completed)
        summary = store.current_summary()
        view.summary = summary
        if pusher.configured:
            ex_total = next(
                (float(e["totalWorkSec"]) for e in summary["exercises"] if e["exerciseId"] == completed.exercise_id),
                completed.work_sec,
            )
            ev = to_conest_workout_set_event(
                completed,
                exercise_set_number=int(row.get("exercise_set_number") or 1),
                exercise_total_work_sec=ex_total,
                session_id=summary["sessionId"],
            )
            threading.Thread(target=pusher.push_event, args=(ev,), daemon=True).start()

    prio_ids = catalog.program_exercise_ids(store.active_program_id())
    engine = WorkoutMonitorEngine(
        catalog,
        vlm,
        priority_ids=prio_ids,
        on_set_completed=_on_set_completed,
        background_submit=(lambda fn: async_vlm.submit_classify(fn, lambda _r, _e: None)) if async_vlm else None,
    )

    def _on_program_change(pid: str) -> None:
        engine.priority_ids = catalog.program_exercise_ids(pid)

    def _live_provider() -> dict:
        with lock:
            return dict(state_snapshot)

    dashboard = FitnessDashboardServer(
        store,
        catalog,
        _live_provider,
        port=DEFAULT_ADMIN_PORT,
        on_program_change=_on_program_change,
    )
    dashboard.start()

    disp = display.Display()
    ts = touchscreen.TouchScreen()
    try:
        cam = camera.Camera(DEFAULT_CAMERA_WIDTH, DEFAULT_CAMERA_HEIGHT, image.Format.FMT_RGB888)
    except Exception:
        cam = camera.Camera(640, 480, image.Format.FMT_RGB888)

    last_face_at = 0.0
    last_touch_pressed = False
    last_touch_pos = (0, 0)
    fps_frames = 0
    fps_t0 = time.monotonic()

    try:
        while not stop_flag and not app.need_exit():
            now = time.monotonic()
            cam_img = cam.read()
            if cam_img is None:
                time.sleep(0.01)
                continue
            rgb = bytes(cam_img.to_bytes())
            w, h = cam_img.width(), cam_img.height()

            poses = pose_adapter.detect_maix_image(cam_img)
            faces = None
            has_enrolled = face_adapter.has_enrolled_target()
            face_interval = 0.45 if tracker.target_track_id is None else 0.90
            if has_enrolled and (now - last_face_at) >= face_interval:
                faces = face_adapter.recognize_maix_image(cam_img)
                last_face_at = now

            tracking = tracker.update(
                now,
                poses,
                faces,
                frame_width=w,
                frame_height=h,
                rgb=rgb,
                has_enrolled_target=has_enrolled,
            )

            # Run edge kinematics synchronously (<1ms), offload OpenBMB VLM calls asynchronously
            prev_state = engine._state
            engine.step(tracking, rgb=rgb, frame_width=w, frame_height=h, run_live_vlm=False)
            if async_vlm is not None and engine._state == "exercising" and not engine._live_classified and len(engine._active_frames) >= 4:
                frames_copy = list(engine._active_frames)
                posture_hint = engine._dominant_posture()
                prio_copy = list(engine.priority_ids)
                engine._live_classified = True

                def _done(res: VisionClassification | None, err):
                    if res is not None:
                        engine._live_classification = res
                        engine.vlm_calls += 1

                async_vlm.submit_classify(
                    lambda: vlm.classify_clip(frames_copy, catalog, posture_hint=posture_hint, priority_ids=prio_copy),
                    _done,
                )

            if prev_state == "exercising" and engine._state != "exercising":
                view.summary = store.current_summary()

            # Touch handling (trigger on release)
            tx, ty, pressed = ts.read()
            if pressed:
                last_touch_pressed = True
                last_touch_pos = (int(tx), int(ty))
            elif last_touch_pressed:
                last_touch_pressed = False
                action = panel.hit_test(*last_touch_pos)
                if action == "enroll":
                    ok = face_adapter.enroll_maix_image(cam_img, label="target")
                    view.toast = "本人人脸已录入，开始追踪" if ok else "未检测到清晰正脸，请面对镜头"
                    view.toast_until = now + 2.5
                elif action == "clear_face":
                    face_adapter.clear_enrolled()
                    tracker.reset_lock()
                    view.toast = "已清除人脸库，请重新录入"
                    view.toast_until = now + 2.5
                elif action == "toggle_page":
                    view.page = "history" if view.page == "live" else "live"
                    view.summary = store.current_summary()
                elif action == "new_session":
                    engine.flush()
                    store.start_new_session()
                    view.summary = store.current_summary()
                    view.toast = "已开启新训练场次"
                    view.toast_until = now + 2.2
                elif action == "exit":
                    stop_flag = True

            fps_frames += 1
            if now - fps_t0 >= 1.0:
                view.fps = fps_frames / max(0.01, now - fps_t0)
                fps_frames = 0
                fps_t0 = now

            est = engine.status(now)
            view.vlm_busy = async_vlm.busy if async_vlm else False
            with lock:
                state_snapshot = {
                    "state": est.state,
                    "stateLabel": {"idle": "待机", "active_pending": "起势中", "exercising": "正在练习", "resting": "组间休息"}.get(est.state, est.state),
                    "targetStatus": est.target_status,
                    "currentExercise": est.current_exercise.name_zh if est.current_exercise else "",
                    "setElapsedSec": est.current_set_elapsed_sec,
                    "restElapsedSec": est.rest_elapsed_sec,
                }

            ui_img = panel.render(
                frame_rgb=rgb,
                frame_w=w,
                frame_h=h,
                tracking=tracking,
                engine=est,
                view=view,
                now=now,
            )
            maix_frame = image.from_bytes(ui_img.width, ui_img.height, image.Format.FMT_RGB888, ui_img.tobytes())
            disp.show(maix_frame)
    finally:
        engine.flush()
        dashboard.stop()
        if async_vlm:
            async_vlm.shutdown()
        try:
            cam.close()
        except Exception:
            pass
        _release_busy()
        if escaped:
            _restore_launcher()


if __name__ == "__main__":
    run_board()
