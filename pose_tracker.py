"""Multi-person gym Pose tracker and Target Identity Lock for MaixCAM2 (CoNest Fit).

Solves crowded gym environments where many people exercise or walk past:
  1. Multi-person Pose detection (`nn.YOLO11` with `yolo11s_pose.mud` / `yolo11n_pose.mud`)
     giving 17 COCO keypoints + bounding box per person at native MaixCAM2 camera
     resolution (1280x720 RGB888, scale-invariant to any camera geometry).
  2. Face recognition (`nn.FaceRecognizer` with `yolo11s_face.mud` + `insghtface_webface_r50.mud`)
     associating verified `"target"` identity and explicitly tagging `"unknown"` faces as
     `bystander` so nearby gym-goers NEVER hijack tracking.
  3. Seamless pose + torso-clothing appearance handoff when the target turns around, lies on
     a bench, or drops to the floor (push-ups, planks, mountain climbers, bench press) where
     the face is temporarily hidden, with appearance-gated association to prevent foreground
     walk-through bystanders from hijacking a seated/occluded target.

Zero top-level MaixPy imports so all tracking & identity-locking logic is unit-testable on
desktop and runs natively on MaixCAM2 AX630C NPU.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import os
from pathlib import Path
from typing import Protocol

try:
    import numpy as _np
except ImportError:  # pragma: no cover
    _np = None

# COCO 17 keypoint indices
KP_NOSE = 0
KP_L_EYE = 1
KP_R_EYE = 2
KP_L_EAR = 3
KP_R_EAR = 4
KP_L_SHOULDER = 5
KP_R_SHOULDER = 6
KP_L_ELBOW = 7
KP_R_ELBOW = 8
KP_L_WRIST = 9
KP_R_WRIST = 10
KP_L_HIP = 11
KP_R_HIP = 12
KP_L_KNEE = 13
KP_R_KNEE = 14
KP_L_ANKLE = 15
KP_R_ANKLE = 16

SKELETON_EDGES: tuple[tuple[int, int], ...] = (
    (KP_L_SHOULDER, KP_R_SHOULDER),
    (KP_L_SHOULDER, KP_L_ELBOW),
    (KP_L_ELBOW, KP_L_WRIST),
    (KP_R_SHOULDER, KP_R_ELBOW),
    (KP_R_ELBOW, KP_R_WRIST),
    (KP_L_SHOULDER, KP_L_HIP),
    (KP_R_SHOULDER, KP_R_HIP),
    (KP_L_HIP, KP_R_HIP),
    (KP_L_HIP, KP_L_KNEE),
    (KP_L_KNEE, KP_L_ANKLE),
    (KP_R_HIP, KP_R_KNEE),
    (KP_R_KNEE, KP_R_ANKLE),
)

DEFAULT_CAMERA_WIDTH = 1280
DEFAULT_CAMERA_HEIGHT = 720
DEFAULT_DATA_DIR = Path(os.environ.get("CONEST_FIT_DATA_DIR", "/var/lib/conest-cam"))
DEFAULT_FACES_PATH = Path(os.environ.get("CONEST_FIT_FACES_PATH", str(DEFAULT_DATA_DIR / "fit_faces.bin")))
DEFAULT_POSE_MODELS = (
    "/root/models/yolo11s_pose.mud",
    "/root/models/yolo11n_pose.mud",
)
DEFAULT_FACE_DETECT_MODELS = (
    "/root/models/yolo11s_face.mud",
    "/root/models/yolov8n_face.mud",
)
DEFAULT_FACE_FEATURE_MODEL = "/root/models/insghtface_webface_r50.mud"

Point = tuple[float, float] | None
BBox = tuple[float, float, float, float]  # (x, y, w, h)


@dataclass(frozen=True)
class PosePerson:
    bbox: BBox
    score: float
    keypoints: tuple[Point, ...]  # length 17

    @property
    def center(self) -> tuple[float, float]:
        x, y, w, h = self.bbox
        return (x + w * 0.5, y + h * 0.5)

    @property
    def area(self) -> float:
        return max(0.0, self.bbox[2]) * max(0.0, self.bbox[3])


@dataclass(frozen=True)
class FaceDetection:
    bbox: BBox
    score: float
    label: str = "unknown"  # "target" | "unknown" | custom label
    similarity: float = 0.0

    @property
    def center(self) -> tuple[float, float]:
        x, y, w, h = self.bbox
        return (x + w * 0.5, y + h * 0.5)


@dataclass
class TrackedPerson:
    track_id: int
    bbox: BBox
    score: float
    keypoints: tuple[Point, ...]
    last_seen: float
    first_seen: float
    role: str = "unverified"       # "target" | "bystander" | "unverified"
    identity_source: str = "none"  # "face" | "pose_reacquire" | "single_person" | "none"
    face_similarity: float = 0.0
    last_face_verified_at: float = 0.0
    bystander_until: float = 0.0
    torso_hist: tuple[float, ...] = ()
    hit_frames: int = 1
    face_votes: int = 0
    bystander_votes: int = 0

    @property
    def center(self) -> tuple[float, float]:
        x, y, w, h = self.bbox
        return (x + w * 0.5, y + h * 0.5)


@dataclass(frozen=True)
class TrackingSnapshot:
    timestamp: float
    tracks: tuple[TrackedPerson, ...]
    target: TrackedPerson | None
    status: str  # "locked_face" | "locked_pose" | "locked_single" | "searching" | "unenrolled"
    bystander_count: int
    face_ran: bool = False


class PoseBackend(Protocol):
    def detect_rgb(self, rgb: bytes, width: int, height: int) -> list[PosePerson]: ...


class FaceBackend(Protocol):
    def has_enrolled_target(self) -> bool: ...
    def recognize_rgb(self, rgb: bytes, width: int, height: int) -> list[FaceDetection]: ...
    def enroll_rgb(self, rgb: bytes, width: int, height: int, label: str = "target") -> bool: ...
    def clear_enrolled(self) -> None: ...


def parse_yolo_pose_points(raw_points: list[int] | tuple[int, ...]) -> tuple[Point, ...]:
    """Convert flat 34-int MaixPy YOLO11-pose points to 17 `(x, y) | None` tuples."""
    pts: list[Point] = []
    n = len(raw_points)
    for i in range(17):
        idx = i * 2
        if idx + 1 < n:
            x, y = float(raw_points[idx]), float(raw_points[idx + 1])
            if x >= 0.0 and y >= 0.0:
                pts.append((x, y))
                continue
        pts.append(None)
    return tuple(pts)


def bbox_iou(a: BBox, b: BBox) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    union = max(1e-6, aw * ah + bw * bh - inter)
    return inter / union


def extract_torso_histogram(
    rgb: bytes | None,
    width: int,
    height: int,
    bbox: BBox,
    keypoints: tuple[Point, ...],
) -> tuple[float, ...]:
    """Compute a compact 48-bin normalized RGB-chromaticity + luma histogram on the torso."""
    if not rgb or width <= 0 or height <= 0 or len(rgb) != width * height * 3:
        return ()

    # Prefer shoulder-to-hip torso box (excludes gym walls/background); fall back to bbox center
    torso_pts = [keypoints[i] for i in (KP_L_SHOULDER, KP_R_SHOULDER, KP_L_HIP, KP_R_HIP) if i < len(keypoints) and keypoints[i] is not None]
    if len(torso_pts) >= 2:
        xs = [p[0] for p in torso_pts if p is not None]
        ys = [p[1] for p in torso_pts if p is not None]
        x1 = max(0, int(min(xs)))
        y1 = max(0, int(min(ys)))
        x2 = min(width, int(max(xs)) + 1)
        y2 = min(height, int(max(ys)) + 1)
        if (x2 - x1) < 10 or (y2 - y1) < 10:
            bx, by, bw, bh = bbox
            x1 = max(0, int(bx + bw * 0.25))
            x2 = min(width, int(bx + bw * 0.75))
            y1 = max(0, int(by + bh * 0.20))
            y2 = min(height, int(by + bh * 0.60))
    else:
        bx, by, bw, bh = bbox
        x1 = max(0, int(bx + bw * 0.25))
        x2 = min(width, int(bx + bw * 0.75))
        y1 = max(0, int(by + bh * 0.20))
        y2 = min(height, int(by + bh * 0.60))

    if x2 - x1 < 4 or y2 - y1 < 4:
        return ()

    if _np is not None:
        arr = _np.frombuffer(rgb, dtype=_np.uint8).reshape((height, width, 3))
        crop = arr[y1:y2:2, x1:x2:2, :]
        if crop.size == 0:
            return ()
        r = crop[:, :, 0] >> 4  # 16 bins
        g = crop[:, :, 1] >> 4
        b = crop[:, :, 2] >> 4
        hr = _np.bincount(r.reshape(-1), minlength=16).astype(_np.float32)
        hg = _np.bincount(g.reshape(-1), minlength=16).astype(_np.float32)
        hb = _np.bincount(b.reshape(-1), minlength=16).astype(_np.float32)
        vec = _np.concatenate([hr, hg, hb])
        norm = float(_np.linalg.norm(vec))
        if norm <= 1e-6:
            return ()
        vec /= norm
        return tuple(round(float(v), 4) for v in vec)

    # Pure-Python fallback (desktop without numpy)
    bins = [0.0] * 48
    step_y = max(1, (y2 - y1) // 16)
    step_x = max(1, (x2 - x1) // 16)
    for py in range(y1, y2, step_y):
        row_off = py * width * 3
        for px in range(x1, x2, step_x):
            off = row_off + px * 3
            bins[rgb[off] >> 4] += 1.0
            bins[16 + (rgb[off + 1] >> 4)] += 1.0
            bins[32 + (rgb[off + 2] >> 4)] += 1.0
    norm = math.sqrt(sum(v * v for v in bins))
    if norm <= 1e-6:
        return ()
    return tuple(round(v / norm, 4) for v in bins)


def histogram_similarity(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    return max(0.0, min(1.0, sum(x * y for x, y in zip(a, b))))


def _blend_hist(old: tuple[float, ...], new: tuple[float, ...], alpha: float = 0.25) -> tuple[float, ...]:
    if not old:
        return new
    if not new or len(old) != len(new):
        return old
    merged = [(1.0 - alpha) * o + alpha * n for o, n in zip(old, new)]
    norm = math.sqrt(sum(v * v for v in merged))
    if norm <= 1e-6:
        return old
    return tuple(round(v / norm, 4) for v in merged)


def _face_belongs_to_person(face: FaceDetection, person: TrackedPerson) -> float:
    """Return association score (>0 if face aligns with person's head), else 0."""
    fcx, fcy = face.center
    px, py, pw, ph = person.bbox
    if pw <= 1.0 or ph <= 1.0:
        return 0.0
    # Reject faces completely outside expanded person bbox
    margin_x = pw * 0.20
    margin_y = ph * 0.20
    if not (px - margin_x <= fcx <= px + pw + margin_x and py - margin_y <= fcy <= py + ph + margin_y):
        return 0.0

    # Prefer explicit head keypoints (nose/eyes/ears) when available
    head_pts = [person.keypoints[i] for i in (KP_NOSE, KP_L_EYE, KP_R_EYE, KP_L_EAR, KP_R_EAR) if person.keypoints[i] is not None]
    if head_pts:
        hx = sum(p[0] for p in head_pts if p is not None) / len(head_pts)
        hy = sum(p[1] for p in head_pts if p is not None) / len(head_pts)
        diag = max(25.0, math.hypot(face.bbox[2], face.bbox[3]) * 1.4, min(pw, ph) * 0.45)
        dist = math.hypot(fcx - hx, fcy - hy)
        if dist <= diag:
            return 1.5 - (dist / max(1.0, diag))

    # Fallback: face lies in upper 48% of person bbox (or horizontal end for floor exercises)
    if px <= fcx <= px + pw and py <= fcy <= py + ph * 0.50:
        rel_x = abs(fcx - (px + pw * 0.5)) / max(1.0, pw * 0.5)
        return max(0.1, 1.0 - 0.5 * rel_x)
    return 0.0


class TargetPersonTracker:
    """Multi-person gym tracker with face-verified target lock and bystander rejection."""

    def __init__(
        self,
        *,
        target_label: str = "target",
        require_face_lock: bool = True,
        face_match_th: float = 0.65,
        bystander_face_conf: float = 0.55,
        occlusion_ttl_sec: float = 4.0,
        reacquire_grace_sec: float = 35.0,
        min_person_height_ratio: float = 0.16,
        exclusion_zones: tuple[BBox, ...] = (),
    ):
        self.target_label = target_label
        self.require_face_lock = require_face_lock
        self.face_match_th = face_match_th
        self.bystander_face_conf = bystander_face_conf
        self.occlusion_ttl_sec = occlusion_ttl_sec
        self.reacquire_grace_sec = reacquire_grace_sec
        self.min_person_height_ratio = min_person_height_ratio
        self.exclusion_zones = exclusion_zones

        self._next_id = 1
        self._tracks: dict[int, TrackedPerson] = {}
        self.target_track_id: int | None = None
        self.target_hist_ema: tuple[float, ...] = ()
        self._last_target_anchor: tuple[float, float, float, float, float] | None = None  # (cx, cy, w, h, ts)
        self._ever_face_locked: bool = False

    def reset_lock(self) -> None:
        self.target_track_id = None
        self.target_hist_ema = ()
        self._last_target_anchor = None
        self._ever_face_locked = False
        for t in self._tracks.values():
            t.role = "unverified"
            t.identity_source = "none"

    def _in_exclusion_zone(self, bbox: BBox) -> bool:
        cx = bbox[0] + bbox[2] * 0.5
        cy = bbox[1] + bbox[3] * 0.5
        for ex, ey, ew, eh in self.exclusion_zones:
            if ex <= cx <= ex + ew and ey <= cy <= ey + eh:
                return True
        return False

    def update(
        self,
        timestamp: float,
        poses: list[PosePerson],
        faces: list[FaceDetection] | None,
        *,
        frame_width: int,
        frame_height: int,
        rgb: bytes | None = None,
        has_enrolled_target: bool = True,
    ) -> TrackingSnapshot:
        # 1. Prune expired tracks
        stale = [tid for tid, t in self._tracks.items() if timestamp - t.last_seen > self.occlusion_ttl_sec]
        for tid in stale:
            if tid == self.target_track_id:
                self.target_track_id = None
            self._tracks.pop(tid, None)

        # 2. Filter tiny distant people & exclusion zones (mirrors/TVs)
        min_h = frame_height * self.min_person_height_ratio
        filtered: list[PosePerson] = []
        for p in poses:
            if self._in_exclusion_zone(p.bbox):
                continue
            # Keep horizontal poses (pushups/planks) whose width is large even if height is smaller
            if max(p.bbox[3], p.bbox[2] * 0.85) < min_h:
                continue
            filtered.append(p)

        # 3. Associate detections to existing tracks (IoU + normalized center proximity + torso appearance)
        cand_hists = [
            extract_torso_histogram(rgb, frame_width, frame_height, p.bbox, p.keypoints)
            for p in filtered
        ]
        matched_tracks: set[int] = set()
        matched_poses: set[int] = set()
        pairs: list[tuple[float, int, int]] = []
        diag_norm = max(1.0, math.hypot(frame_width, frame_height))

        for tid, tr in self._tracks.items():
            tcx, tcy = tr.center
            is_target_track = (tid == self.target_track_id)
            ref_hist = (self.target_hist_ema or tr.torso_hist) if is_target_track else tr.torso_hist
            for pidx, p in enumerate(filtered):
                iou = bbox_iou(tr.bbox, p.bbox)
                pcx, pcy = p.center
                dist_norm = math.hypot(pcx - tcx, pcy - tcy) / diag_norm
                dx_ratio = abs(pcx - tcx) / max(1.0, float(frame_width))
                # Allow slightly looser matching on the active target so sudden standing<->floor transition keeps track
                max_dist = 0.22 if is_target_track else 0.14
                if iou < 0.15 and dist_norm > max_dist:
                    continue

                cand_hist = cand_hists[pidx]
                hist_sim = histogram_similarity(ref_hist, cand_hist) if (ref_hist and cand_hist) else None

                # Crowded-gym anti-hijack guard: prevent locked target from jumping laterally onto
                # a differently-clothed foreground bystander while preserving in-place vertical
                # standing<->floor/bench transitions at the same X coordinate.
                if is_target_track and hist_sim is not None:
                    if dx_ratio >= 0.08 and iou < 0.22 and hist_sim < 0.54:
                        continue
                    if dx_ratio >= 0.12 and hist_sim < 0.50:
                        continue

                prox = max(0.0, 1.0 - dist_norm / max_dist)
                if is_target_track and hist_sim is not None:
                    score = iou * 1.8 + prox * 1.0 + hist_sim * 1.4
                else:
                    score = iou * 2.0 + prox
                pairs.append((score, tid, pidx))

        pairs.sort(key=lambda item: item[0], reverse=True)
        active_ids: set[int] = set()
        for _, tid, pidx in pairs:
            if tid in matched_tracks or pidx in matched_poses:
                continue
            matched_tracks.add(tid)
            matched_poses.add(pidx)
            active_ids.add(tid)
            p = filtered[pidx]
            tr = self._tracks[tid]
            tr.bbox = p.bbox
            tr.score = p.score
            tr.keypoints = p.keypoints
            tr.last_seen = timestamp
            tr.hit_frames += 1
            hist = cand_hists[pidx]
            if hist:
                if tid == self.target_track_id and self.target_hist_ema:
                    if histogram_similarity(self.target_hist_ema, hist) >= 0.58:
                        tr.torso_hist = _blend_hist(tr.torso_hist, hist, alpha=0.25)
                else:
                    tr.torso_hist = _blend_hist(tr.torso_hist, hist, alpha=0.25)

        for pidx, p in enumerate(filtered):
            if pidx in matched_poses:
                continue
            tid = self._next_id
            self._next_id += 1
            hist = cand_hists[pidx]
            self._tracks[tid] = TrackedPerson(
                track_id=tid,
                bbox=p.bbox,
                score=p.score,
                keypoints=p.keypoints,
                last_seen=timestamp,
                first_seen=timestamp,
                torso_hist=hist,
            )
            active_ids.add(tid)

        # 4. Associate face recognitions (strongest identity signal in crowded gym)
        face_ran = faces is not None
        if faces:
            for face in faces:
                best_tid: int | None = None
                best_assoc = 0.0
                for tid in active_ids:
                    assoc = _face_belongs_to_person(face, self._tracks[tid])
                    if assoc > best_assoc:
                        best_assoc = assoc
                        best_tid = tid
                if best_tid is None:
                    continue
                tr = self._tracks[best_tid]
                if face.label == self.target_label and face.similarity >= self.face_match_th:
                    # Target verified by face!
                    if self.target_track_id is not None and self.target_track_id != best_tid and self.target_track_id in self._tracks:
                        prev = self._tracks[self.target_track_id]
                        if prev.role == "target":
                            prev.role = "unverified"
                    self.target_track_id = best_tid
                    self._ever_face_locked = True
                    tr.role = "target"
                    tr.identity_source = "face"
                    tr.face_similarity = face.similarity
                    tr.last_face_verified_at = timestamp
                    tr.bystander_until = 0.0
                    tr.face_votes += 1
                    if tr.torso_hist:
                        self.target_hist_ema = _blend_hist(self.target_hist_ema, tr.torso_hist, alpha=0.35)
                elif face.label == "unknown" and face.score >= self.bystander_face_conf:
                    # Confirmed non-target face -> tag as bystander unless recently face-verified as target
                    if timestamp - tr.last_face_verified_at > 2.0:
                        tr.bystander_votes += 1
                        if tr.bystander_votes >= 1 and tr.track_id != self.target_track_id:
                            tr.role = "bystander"
                            tr.bystander_until = timestamp + 25.0
                        elif tr.track_id == self.target_track_id and tr.bystander_votes >= 3 and (timestamp - tr.last_face_verified_at > 6.0):
                            # Even an old re-acquired track gets demoted if 3 clear non-target faces appear on it
                            tr.role = "bystander"
                            tr.bystander_until = timestamp + 25.0
                            self.target_track_id = None

        # 5. If locked target disappeared (occlusion or sudden standing->floor transition),
        #    re-acquire ONLY among non-bystander tracks in the same workout zone + similar clothing!
        current_target = self._tracks.get(self.target_track_id) if self.target_track_id is not None else None
        if (current_target is None or current_target.track_id not in active_ids) and self._last_target_anchor is not None:
            acx, acy, aw, ah, ats = self._last_target_anchor
            if timestamp - ats <= self.reacquire_grace_sec:
                best_cand: TrackedPerson | None = None
                best_score = 0.0
                for tid in active_ids:
                    tr = self._tracks[tid]
                    if tr.role == "bystander" or tr.bystander_votes >= 1 or timestamp < tr.bystander_until:
                        continue
                    tcx, tcy = tr.center
                    dx = abs(tcx - acx) / max(1.0, float(frame_width))
                    dy = abs(tcy - acy) / max(1.0, float(frame_height))
                    if dx > 0.28 or dy > 0.42:
                        continue
                    hist_sim = histogram_similarity(self.target_hist_ema, tr.torso_hist) if (self.target_hist_ema and tr.torso_hist) else 0.60
                    min_hist_sim = 0.35 if dx <= 0.08 else 0.54
                    if self.target_hist_ema and tr.torso_hist and hist_sim < min_hist_sim:
                        continue
                    score = (1.0 - dx / 0.28) * 0.45 + (1.0 - dy / 0.42) * 0.20 + hist_sim * 0.35
                    if score > best_score:
                        best_score = score
                        best_cand = tr
                if best_cand is not None and best_score >= 0.45:
                    self.target_track_id = best_cand.track_id
                    best_cand.role = "target"
                    best_cand.identity_source = "pose_reacquire"
                    current_target = best_cand

        # 6. Single-person fallback ONLY when explicitly allowed (require_face_lock=False)
        if current_target is None and not self.require_face_lock and active_ids:
            non_bystanders = [self._tracks[tid] for tid in active_ids if self._tracks[tid].role != "bystander"]
            if non_bystanders:
                best_cand = max(non_bystanders, key=lambda t: t.bbox[2] * t.bbox[3])
                self.target_track_id = best_cand.track_id
                best_cand.role = "target"
                best_cand.identity_source = "single_person"
                current_target = best_cand

        # 7. Refresh anchor & status
        visible_target = current_target if (current_target is not None and current_target.track_id in active_ids) else None
        if visible_target is not None:
            vcx, vcy = visible_target.center
            self._last_target_anchor = (vcx, vcy, visible_target.bbox[2], visible_target.bbox[3], timestamp)
            if visible_target.torso_hist and visible_target.identity_source == "face":
                if not self.target_hist_ema or histogram_similarity(self.target_hist_ema, visible_target.torso_hist) >= 0.58:
                    self.target_hist_ema = _blend_hist(self.target_hist_ema, visible_target.torso_hist, alpha=0.15)

        visible_tracks = tuple(self._tracks[tid] for tid in sorted(active_ids))
        bystander_count = sum(1 for t in visible_tracks if t.track_id != (visible_target.track_id if visible_target else -1))

        if self.require_face_lock and not has_enrolled_target and not self._ever_face_locked:
            status = "unenrolled"
        elif visible_target is not None:
            if visible_target.identity_source == "face":
                status = "locked_face"
            elif visible_target.identity_source == "pose_reacquire":
                status = "locked_pose"
            else:
                status = "locked_single"
        else:
            status = "searching"

        return TrackingSnapshot(
            timestamp=timestamp,
            tracks=visible_tracks,
            target=visible_target,
            status=status,
            bystander_count=bystander_count,
            face_ran=face_ran,
        )


# ---------------------------------------------------------------------------
# Lazy MaixPy NPU adapters (only imported when running on MaixCAM2 board)
# ---------------------------------------------------------------------------

class MaixPoseAdapter:
    """Lazy MaixPy YOLO11-Pose adapter running natively on MaixCAM2 AX630C NPU."""

    def __init__(self, model_path: str = "", *, conf_th: float = 0.45, iou_th: float = 0.45, keypoint_th: float = 0.35):
        from maix import image, nn  # type: ignore

        self._image = image
        chosen = model_path or os.environ.get("CONEST_FIT_POSE_MODEL", "").strip()
        if not chosen:
            for candidate in DEFAULT_POSE_MODELS:
                if Path(candidate).is_file():
                    chosen = candidate
                    break
        if not chosen:
            raise FileNotFoundError("No YOLO11 pose .mud model found in /root/models")
        self.model_path = chosen
        self.conf_th = conf_th
        self.iou_th = iou_th
        self.keypoint_th = keypoint_th
        self._det = nn.YOLO11(model=chosen, dual_buff=False)
        self.input_width = int(self._det.input_width())
        self.input_height = int(self._det.input_height())

    def detect_maix_image(self, img) -> list[PosePerson]:
        objs = self._det.detect(img, conf_th=self.conf_th, iou_th=self.iou_th, keypoint_th=self.keypoint_th)
        out: list[PosePerson] = []
        for obj in objs:
            pts = parse_yolo_pose_points(obj.points)
            out.append(PosePerson(
                bbox=(float(obj.x), float(obj.y), float(obj.w), float(obj.h)),
                score=float(obj.score),
                keypoints=pts,
            ))
        return out

    def detect_rgb(self, rgb: bytes, width: int, height: int) -> list[PosePerson]:
        img = self._image.from_bytes(width, height, self._image.Format.FMT_RGB888, rgb)
        return self.detect_maix_image(img)


class MaixFaceAdapter:
    """Lazy MaixPy FaceRecognizer adapter running natively on MaixCAM2 AX630C NPU."""

    def __init__(
        self,
        *,
        detect_model: str = "",
        feature_model: str = DEFAULT_FACE_FEATURE_MODEL,
        faces_path: Path = DEFAULT_FACES_PATH,
        conf_th: float = 0.50,
        iou_th: float = 0.45,
        compare_th: float = 0.68,
    ):
        from maix import image, nn  # type: ignore

        self._image = image
        det = detect_model or os.environ.get("CONEST_FIT_FACE_DET_MODEL", "").strip()
        if not det:
            for cand in DEFAULT_FACE_DETECT_MODELS:
                if Path(cand).is_file():
                    det = cand
                    break
        feat_env = os.environ.get("CONEST_FIT_FACE_FEAT_MODEL", "").strip()
        if feat_env and feature_model == DEFAULT_FACE_FEATURE_MODEL:
            feature_model = feat_env
        if not det or not Path(feature_model).is_file():
            raise FileNotFoundError("FaceRecognizer .mud models missing in /root/models")
        self.detect_model = det
        self.feature_model = feature_model
        self.faces_path = Path(faces_path)
        self.conf_th = conf_th
        self.iou_th = iou_th
        self.compare_th = compare_th
        self._rec = nn.FaceRecognizer(detect_model=det, feature_model=feature_model, dual_buff=False)
        self.input_width = int(self._rec.input_width())
        self.input_height = int(self._rec.input_height())
        if self.faces_path.is_file():
            try:
                self._rec.load_faces(str(self.faces_path))
            except Exception:
                pass

    def has_enrolled_target(self) -> bool:
        try:
            labels = list(self._rec.labels)
            return any(str(lbl) != "unknown" for lbl in labels)
        except Exception:
            return False

    def recognize_maix_image(self, img) -> list[FaceDetection]:
        faces = self._rec.recognize(img, self.conf_th, self.iou_th, self.compare_th, False, False)
        labels = list(self._rec.labels)
        out: list[FaceDetection] = []
        for f in faces:
            cid = int(f.class_id)
            lbl = str(labels[cid]) if 0 <= cid < len(labels) else "unknown"
            score = float(f.score)
            sim = score if lbl != "unknown" else 0.0
            out.append(FaceDetection(
                bbox=(float(f.x), float(f.y), float(f.w), float(f.h)),
                score=score,
                label=lbl,
                similarity=sim,
            ))
        return out

    def recognize_rgb(self, rgb: bytes, width: int, height: int) -> list[FaceDetection]:
        img = self._image.from_bytes(width, height, self._image.Format.FMT_RGB888, rgb)
        return self.recognize_maix_image(img)

    def enroll_maix_image(self, img, label: str = "target") -> bool:
        faces = self._rec.recognize(img, self.conf_th, self.iou_th, self.compare_th, True, False)
        if not faces or len(faces) == 0:
            return False
        # Pick largest high-confidence face in frame
        best = max(faces, key=lambda f: float(f.w) * float(f.h))
        self._rec.add_face(best, label)
        self._persist_faces()
        return True

    def enroll_rgb(self, rgb: bytes, width: int, height: int, label: str = "target") -> bool:
        img = self._image.from_bytes(width, height, self._image.Format.FMT_RGB888, rgb)
        return self.enroll_maix_image(img, label=label)

    def clear_enrolled(self) -> None:
        try:
            while len(self._rec.labels) > 1:
                self._rec.remove_face(0)
        except Exception:
            pass
        try:
            if self.faces_path.exists():
                self.faces_path.unlink()
        except OSError:
            pass

    def _persist_faces(self) -> None:
        self.faces_path.parent.mkdir(parents=True, exist_ok=True)
        self._rec.save_faces(str(self.faces_path))
        try:
            import os
            os.chmod(str(self.faces_path), 0o600)
        except OSError:
            pass
