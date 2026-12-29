"""Offline deterministic unit & integration tests for CoNest Fit (desktop + board).

Zero network, zero real API keys, zero MaixPy hardware dependency.
Run: python pineacam-client/fitness/test_fitness.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from PIL import Image

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from exercise_catalog import DEFAULT_CATALOG_PATH, ExerciseCatalog  # noqa: E402
from fitness_ui import FitnessPanel, FitViewState  # noqa: E402
from pose_tracker import (  # noqa: E402
    FaceDetection,
    PosePerson,
    TargetPersonTracker,
    parse_yolo_pose_points,
)
from workout_engine import (  # noqa: E402
    SampledFrame,
    VisionClassification,
    WorkoutMonitorEngine,
    render_target_context_jpeg,
)
from workout_log import WorkoutLogStore, to_conest_workout_set_event  # noqa: E402


def _make_standing_pose(cx: float, base_y: float, arm_lift: float = 0.0, squat_drop: float = 0.0) -> PosePerson:
    """Synthesize a clean 17-point COCO upright pose."""
    top_y = base_y - 300.0 + squat_drop
    sh_y = top_y + 55.0
    hip_y = top_y + 150.0
    knee_y = top_y + 225.0 - squat_drop * 0.35
    ankle_y = base_y
    wrist_y = sh_y + 70.0 - arm_lift * 120.0
    wrist_dx = 34.0 + arm_lift * 40.0
    pts = (
        (cx, top_y + 15.0),               # 0 nose
        (cx - 8.0, top_y + 10.0),         # 1 l_eye
        (cx + 8.0, top_y + 10.0),         # 2 r_eye
        (cx - 15.0, top_y + 14.0),        # 3 l_ear
        (cx + 15.0, top_y + 14.0),        # 4 r_ear
        (cx - 28.0, sh_y),                # 5 l_sh
        (cx + 28.0, sh_y),                # 6 r_sh
        (cx - 38.0, (sh_y + wrist_y) * 0.5),  # 7 l_el
        (cx + 38.0, (sh_y + wrist_y) * 0.5),  # 8 r_el
        (cx - wrist_dx, wrist_y),         # 9 l_wr
        (cx + wrist_dx, wrist_y),         # 10 r_wr
        (cx - 22.0, hip_y),               # 11 l_hip
        (cx + 22.0, hip_y),               # 12 r_hip
        (cx - 24.0, knee_y),              # 13 l_knee
        (cx + 24.0, knee_y),              # 14 r_knee
        (cx - 24.0, ankle_y),             # 15 l_ank
        (cx + 24.0, ankle_y),             # 16 r_ank
    )
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    bbox = (min(xs) - 10.0, max(0.0, min(ys) - 15.0), max(xs) - min(xs) + 20.0, max(ys) - min(ys) + 20.0)
    return PosePerson(bbox=bbox, score=0.92, keypoints=pts)


def _make_prone_pose(cx: float, floor_y: float, dip: float = 0.0, knee_drive: float = 0.0) -> PosePerson:
    """Synthesize a 17-point horizontal floor pose (push-up / plank / mountain climber)."""
    head_x = cx - 95.0
    sh_x = cx - 65.0
    sh_y = floor_y - 75.0 + dip * 42.0
    hip_x = cx + 10.0
    hip_y = floor_y - 68.0 + dip * 22.0
    knee_x = cx + 65.0 - knee_drive * 52.0
    knee_y = floor_y - 40.0
    ank_x = cx + 115.0 - knee_drive * 35.0
    ank_y = floor_y - 12.0
    pts = (
        (head_x, sh_y - 8.0),             # 0 nose
        None, None, None, None,           # eyes/ears hidden when facing floor
        (sh_x, sh_y),                     # 5 l_sh
        (sh_x + 4.0, sh_y + 4.0),         # 6 r_sh
        (sh_x - 8.0, (sh_y + floor_y) * 0.5),
        (sh_x - 4.0, (sh_y + floor_y) * 0.5),
        (sh_x - 6.0, floor_y - 6.0),      # 9 l_wr
        (sh_x + 2.0, floor_y - 6.0),      # 10 r_wr
        (hip_x, hip_y),                   # 11 l_hip
        (hip_x + 4.0, hip_y + 3.0),       # 12 r_hip
        (knee_x, knee_y),                 # 13 l_knee
        (cx + 68.0, floor_y - 36.0),      # 14 r_knee
        (ank_x, ank_y),                   # 15 l_ank
        (cx + 118.0, floor_y - 10.0),     # 16 r_ank
    )
    valid = [p for p in pts if p is not None]
    xs = [p[0] for p in valid]
    ys = [p[1] for p in valid]
    bbox = (min(xs) - 10.0, min(ys) - 12.0, max(xs) - min(xs) + 20.0, max(ys) - min(ys) + 20.0)
    return PosePerson(bbox=bbox, score=0.90, keypoints=pts)


def _dummy_rgb(w: int = 640, h: int = 480) -> bytes:
    im = Image.new("RGB", (w, h), (35, 45, 55))
    # Left person green jersey, right bystander blue jersey
    for y in range(150, 320):
        for x in range(120, 200):
            im.putpixel((x, y), (40, 170, 90))
        for x in range(440, 520):
            im.putpixel((x, y), (50, 80, 190))
    return im.tobytes()


class _FakeClassifier:
    def __init__(self, responses: list[VisionClassification]):
        self._responses = list(responses)
        self.calls = 0
        self.last_frame_count = 0

    def classify_clip(self, frames: list[SampledFrame], catalog: ExerciseCatalog, **kwargs) -> VisionClassification:
        self.calls += 1
        self.last_frame_count = len(frames)
        idx = min(self.calls - 1, len(self._responses) - 1)
        return self._responses[idx]


class CoNestFitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = ExerciseCatalog.load(DEFAULT_CATALOG_PATH)
        cls.rgb = _dummy_rgb()

    def test_01_catalog_convergence_from_one_more_rep(self):
        self.assertGreaterEqual(len(self.catalog.core), 65)
        self.assertEqual(len(self.catalog.by_id), 1324)

        # Direct ID convergence
        bp = self.catalog.converge(exercise_id="0025")
        self.assertIsNotNone(bp)
        self.assertEqual(bp.name_zh, "杠铃卧推")

        # Gym slang / Traditional Chinese alias convergence (from GY7RPyqS7Xw)
        pu = self.catalog.converge(suggested_name_zh="伏地挺身", equipment="body weight")
        self.assertIsNotNone(pu)
        self.assertEqual(pu.id, "0662")

        plank = self.catalog.converge(suggested_name_zh="棒式撐體", equipment="自重")
        self.assertIsNotNone(plank)
        self.assertEqual(plank.id, "0464")
        self.assertEqual(plank.mode, "hold")

        jj = self.catalog.converge(suggested_name_zh="開合跳")
        self.assertIsNotNone(jj)
        self.assertEqual(jj.id, "3224")

        # Fallback convergence into non-core full 1,324 index
        niche = self.catalog.converge(
            exercise_id="other",
            suggested_name_zh="杠铃直腿硬拉",
            suggested_name_en="barbell straight leg deadlift",
            equipment="barbell",
        )
        self.assertIsNotNone(niche)
        self.assertEqual(niche.id, "0116")

        prompt_text = self.catalog.format_prompt_catalog(priority_ids=self.catalog.program_exercise_ids("ppl"))
        self.assertIn("0025", prompt_text)
        self.assertIn("当前优先训练计划候选", prompt_text)

    def test_02_parse_maix_pose_points(self):
        raw = [100, 50, -1, -1] + [200, 200] * 15
        pts = parse_yolo_pose_points(raw)
        self.assertEqual(len(pts), 17)
        self.assertEqual(pts[0], (100.0, 50.0))
        self.assertIsNone(pts[1])

    def test_03_multiperson_gym_target_lock_and_bystander_rejection(self):
        tracker = TargetPersonTracker(require_face_lock=True)
        # Frame 0: target on left (x=160), gym bystander on right (x=480)
        p_left = _make_standing_pose(160.0, 440.0)
        p_right = _make_standing_pose(480.0, 440.0)
        f_target = FaceDetection(bbox=(142.0, 145.0, 36.0, 36.0), score=0.91, label="target", similarity=0.86)
        f_other = FaceDetection(bbox=(462.0, 145.0, 36.0, 36.0), score=0.90, label="unknown", similarity=0.0)

        snap0 = tracker.update(0.0, [p_left, p_right], [f_target, f_other], frame_width=640, frame_height=480, rgb=self.rgb)
        self.assertEqual(snap0.status, "locked_face")
        self.assertIsNotNone(snap0.target)
        self.assertAlmostEqual(snap0.target.center[0], 160.0, delta=25.0)
        self.assertEqual(snap0.bystander_count, 1)

        # Frame 1: target drops to floor (face hidden!) while bystander keeps standing & moving on right
        p_left_prone = _make_prone_pose(160.0, 430.0, dip=0.4)
        p_right_active = _make_standing_pose(480.0, 440.0, arm_lift=0.9)
        snap1 = tracker.update(0.5, [p_left_prone, p_right_active], [f_other], frame_width=640, frame_height=480, rgb=self.rgb)
        self.assertIsNotNone(snap1.target)
        # Must stay locked on left target (NOT hijack right bystander!)
        self.assertLess(snap1.target.center[0], 280.0)

        # Frame 2: target temporarily leaves camera completely; bystander continues alone -> target MUST be None!
        snap2 = tracker.update(6.0, [p_right_active], [f_other], frame_width=640, frame_height=480, rgb=self.rgb)
        self.assertIsNone(snap2.target)
        self.assertEqual(snap2.status, "searching")

    def test_04_multiset_workout_and_bystander_immunity_end_to_end(self):
        jj_item = self.catalog.get("3224")
        pu_item = self.catalog.get("0662")
        self.assertIsNotNone(jj_item)
        self.assertIsNotNone(pu_item)

        fake_vlm = _FakeClassifier([
            VisionClassification(is_exercising=True, exercise=jj_item, mode="rep", estimated_reps=10, confidence="high", reason="开合跳第1组"),
            VisionClassification(is_exercising=True, exercise=jj_item, mode="rep", estimated_reps=10, confidence="high", reason="开合跳第1组确认"),
            VisionClassification(is_exercising=True, exercise=jj_item, mode="rep", estimated_reps=11, confidence="high", reason="开合跳第2组"),
            VisionClassification(is_exercising=True, exercise=jj_item, mode="rep", estimated_reps=11, confidence="high", reason="开合跳第2组确认"),
            VisionClassification(is_exercising=True, exercise=pu_item, mode="rep", estimated_reps=8, confidence="high", reason="俯卧撑第1组"),
            VisionClassification(is_exercising=True, exercise=pu_item, mode="rep", estimated_reps=8, confidence="high", reason="俯卧撑第1组确认"),
        ])

        tracker = TargetPersonTracker(require_face_lock=True)
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "fitness_log.json"
            store = WorkoutLogStore(log_path)
            engine = WorkoutMonitorEngine(
                self.catalog,
                fake_vlm,
                min_active_sec=2.0,
                rest_confirm_sec=4.0,
                min_set_duration_sec=3.5,
                live_classify_after_sec=4.0,
                on_set_completed=store.record_set,
            )

            f_target = FaceDetection(bbox=(142.0, 145.0, 36.0, 36.0), score=0.92, label="target", similarity=0.88)
            f_other = FaceDetection(bbox=(462.0, 145.0, 36.0, 36.0), score=0.92, label="unknown", similarity=0.0)

            # Timeline at 5 fps:
            # 0-3s idle | 3-11s JJ Set 1 | 11-18s Rest 1 (bystander STILL exercising!)
            # 18-26s JJ Set 2 | 26-33s Rest 2 | 33-41s Push-up Set 1 | 41-48s Rest 3
            for step_i in range(48 * 5):
                ts = step_i * 0.2
                bystander_lift = 0.5 + 0.5 * math.sin(ts * 6.0)
                p_bystander = _make_standing_pose(480.0, 440.0, arm_lift=bystander_lift)

                if 3.0 <= ts < 11.0 or 18.0 <= ts < 26.0:
                    p_target = _make_standing_pose(160.0, 440.0, arm_lift=0.5 + 0.5 * math.sin(ts * 5.0))
                    faces = [f_target, f_other] if step_i % 5 == 0 else None
                elif 33.0 <= ts < 41.0:
                    p_target = _make_prone_pose(160.0, 430.0, dip=0.5 + 0.5 * math.sin(ts * 3.5))
                    faces = [f_other] if step_i % 5 == 0 else None
                else:
                    p_target = _make_standing_pose(160.0, 440.0, arm_lift=0.0)
                    faces = [f_target, f_other] if step_i % 5 == 0 else None

                snap = tracker.update(ts, [p_target, p_bystander], faces, frame_width=640, frame_height=480, rgb=self.rgb)
                engine.step(snap, rgb=self.rgb, frame_width=640, frame_height=480, wall_clock_base=1_700_000_000.0)

            engine.flush(wall_clock_base=1_700_000_000.0)
            summary = store.current_summary()
            self.assertEqual(summary["totalSets"], 3)
            by_ex = {e["exerciseId"]: e for e in summary["exercises"]}
            self.assertEqual(by_ex["3224"]["setsCount"], 2)
            self.assertEqual(by_ex["0662"]["setsCount"], 1)
            # Check inter-set rest time is accurately tracked (~7s between sets, tight tolerance)
            set1 = by_ex["3224"]["sets"][0]
            set2 = by_ex["3224"]["sets"][1]
            self.assertAlmostEqual(set1["workSec"], 8.0, delta=1.2)
            self.assertIsNotNone(set2["restBeforeSec"])
            self.assertAlmostEqual(set2["restBeforeSec"], 7.0, delta=1.2)

            # Verify CoNest DeviceEventEnvelope schema compatibility
            ev = to_conest_workout_set_event(
                engine.completed_sets[0],
                exercise_set_number=1,
                exercise_total_work_sec=by_ex["3224"]["totalWorkSec"],
                session_id=summary["sessionId"],
            )
            self.assertEqual(ev["eventType"], "workout_set")
            self.assertEqual(ev["category"], "fitness")
            self.assertEqual(ev["payload"]["exerciseId"], "3224")

            # Verify reload persistence
            reloaded = WorkoutLogStore(log_path).current_summary()
            self.assertEqual(reloaded["totalSets"], 3)

    def test_05_vlm_rejects_false_positive_non_exercise_activity(self):
        reject_vlm = _FakeClassifier([
            VisionClassification(is_exercising=False, exercise=None, confidence="high", reason="目标人在看手机"),
        ])
        tracker = TargetPersonTracker(require_face_lock=False)
        engine = WorkoutMonitorEngine(self.catalog, reject_vlm, min_active_sec=1.5, rest_confirm_sec=3.0, min_set_duration_sec=2.5)
        for i in range(60):
            ts = i * 0.2
            lift = 0.5 + 0.5 * math.sin(ts * 4.0) if ts < 5.0 else 0.0
            snap = tracker.update(ts, [_make_standing_pose(320.0, 440.0, arm_lift=lift)], None, frame_width=640, frame_height=480, rgb=self.rgb)
            engine.step(snap, rgb=self.rgb, frame_width=640, frame_height=480)
        engine.flush()
        self.assertEqual(len(engine.completed_sets), 0)
        self.assertIn("手机", engine.last_rejected_reason)

    def test_06_target_context_jpeg_and_ui_render(self):
        jpg = render_target_context_jpeg(self.rgb, 640, 480, (110.0, 120.0, 100.0, 320.0), [(430.0, 120.0, 100.0, 320.0)])
        self.assertGreater(len(jpg), 1000)

        panel = FitnessPanel()
        tracker = TargetPersonTracker(require_face_lock=False)
        snap = tracker.update(1.0, [_make_standing_pose(160.0, 440.0)], None, frame_width=640, frame_height=480, rgb=self.rgb)
        engine = WorkoutMonitorEngine(self.catalog, None)
        view = FitViewState(fps=12.0, summary={"totalSets": 0, "exercises": []})
        im_live = panel.render(frame_rgb=self.rgb, frame_w=640, frame_h=480, tracking=snap, engine=engine.status(1.0), view=view, now=1.0)
        self.assertEqual(im_live.size, (640, 480))
        view.page = "history"
        im_hist = panel.render(frame_rgb=self.rgb, frame_w=640, frame_h=480, tracking=snap, engine=engine.status(1.0), view=view, now=1.0)
        self.assertEqual(im_hist.size, (640, 480))
        self.assertEqual(panel.hit_test(60, 445), "enroll")
        self.assertEqual(panel.hit_test(580, 445), "exit")

    def test_07_posture_switch_split_preserves_timestamps(self):
        jj_item = self.catalog.get("3224")
        pu_item = self.catalog.get("0662")
        fake_vlm = _FakeClassifier([
            VisionClassification(is_exercising=True, exercise=jj_item, mode="rep", estimated_reps=6, confidence="high", reason="开合跳"),
            VisionClassification(is_exercising=True, exercise=pu_item, mode="rep", estimated_reps=5, confidence="high", reason="俯卧撑"),
        ])
        tracker = TargetPersonTracker(require_face_lock=False)
        engine = WorkoutMonitorEngine(self.catalog, fake_vlm, min_active_sec=1.5, rest_confirm_sec=3.0, min_set_duration_sec=3.0)
        # 10s..16s standing active, immediately switch at 16s..23s prone active (no rest), then 23s..28s idle
        for i in range(10 * 5, 28 * 5):
            ts = i * 0.2
            if 10.0 <= ts < 16.0:
                pose = _make_standing_pose(320.0, 440.0, arm_lift=0.5 + 0.5 * math.sin(ts * 5.0))
            elif 16.0 <= ts < 23.0:
                pose = _make_prone_pose(320.0, 430.0, dip=0.5 + 0.5 * math.sin(ts * 4.0))
            else:
                pose = _make_standing_pose(320.0, 440.0, arm_lift=0.0)
            snap = tracker.update(ts, [pose], None, frame_width=640, frame_height=480, rgb=self.rgb)
            engine.step(snap, rgb=self.rgb, frame_width=640, frame_height=480, run_live_vlm=False)
        engine.flush()
        self.assertEqual(len(engine.completed_sets), 2)
        s1, s2 = engine.completed_sets[0], engine.completed_sets[1]
        self.assertGreaterEqual(s1.started_at, 9.8)
        self.assertGreaterEqual(s2.started_at, 15.5)  # Must NEVER reset to 0.0!
        self.assertLessEqual(s2.work_sec, 8.0)

    def test_08_seated_rest_with_occasional_twitches_closes_set(self):
        sp_item = self.catalog.get("0405")
        fake_vlm = _FakeClassifier([
            VisionClassification(is_exercising=True, exercise=sp_item, mode="rep", estimated_reps=8, confidence="high", reason="坐姿肩推"),
        ])
        tracker = TargetPersonTracker(require_face_lock=False)
        engine = WorkoutMonitorEngine(self.catalog, fake_vlm, min_active_sec=2.0, rest_confirm_sec=4.5, min_set_duration_sec=3.5)
        # 0..8s active seated shoulder press (deep bent knees = seated!), then 8..16s seated resting
        # with one brief hand twitch every 2.4s (must STILL close the set cleanly!)
        for i in range(16 * 5):
            ts = i * 0.2
            if ts < 8.0:
                pose = _make_standing_pose(320.0, 440.0, arm_lift=0.5 + 0.5 * math.sin(ts * 4.5), squat_drop=90.0)
            else:
                twitch = 0.25 if (i % 12 == 0) else 0.0
                pose = _make_standing_pose(320.0, 440.0, arm_lift=twitch, squat_drop=90.0)
            snap = tracker.update(ts, [pose], None, frame_width=640, frame_height=480, rgb=self.rgb)
            engine.step(snap, rgb=self.rgb, frame_width=640, frame_height=480, run_live_vlm=False)
        # Should have already closed into resting BEFORE flush!
        self.assertEqual(engine.status(16.0).state, "resting")
        self.assertEqual(len(engine.completed_sets), 1)
        self.assertLessEqual(engine.completed_sets[0].work_sec, 9.5)

    def test_09_slow_eccentric_set_preserved_and_short_demo_filtered(self):
        # Verify equivalent gym synonyms appear in formatted catalog prompt
        prompt_cat = self.catalog.format_prompt_catalog()
        self.assertIn("0378:哑铃后飞鸟", prompt_cat)
        self.assertIn("俯身哑铃反向飞鸟", prompt_cat)
        self.assertIn("0405:哑铃坐姿肩推", prompt_cat)
        self.assertIn("0592:杠杆机牧师凳弯举", prompt_cat)
        self.assertIn("2188:哑铃坐姿肱三头肌伸展", prompt_cat)
        self.assertEqual(self.catalog.converge(suggested_name_zh="坐姿哑铃过头臂屈伸", equipment="dumbbell").id, "2188")
        self.assertEqual(self.catalog.converge(suggested_name_zh="牧师凳弯举机", equipment="machine").id, "0592")

        rd_item = self.catalog.get("0378")
        self.assertIsNotNone(rd_item)
        fake_vlm = _FakeClassifier([
            VisionClassification(is_exercising=True, exercise=rd_item, mode="rep", estimated_reps=10, confidence="high", reason="俯身哑铃反向飞鸟慢放"),
        ])
        tracker = TargetPersonTracker(require_face_lock=False)
        # Use new production defaults: min_set_duration_sec=12.0, rest_confirm_sec=8.0
        engine = WorkoutMonitorEngine(self.catalog, fake_vlm)
        # 0..7s: brief 7s demo/pickup -> MUST be filtered out (< 12s!)
        # 7..17s: 10s rest
        # 17..45s: 28s slow-eccentric set (1.2s concentric up + 1.5s peak isometric hold + 2.3s slow eccentric down) -> MUST stay ONE continuous set!
        # 45..58s: 13s rest
        for i in range(58 * 5):
            ts = i * 0.2
            if 0.0 <= ts < 7.0:
                lift = 0.5 + 0.5 * math.sin(ts * 4.0)
            elif 17.0 <= ts < 45.0:
                phase = (ts - 17.0) % 5.0
                if phase < 1.2:
                    lift = 1.6 * (phase / 1.2)
                elif phase < 2.7:
                    lift = 1.6  # 1.5s static peak squeeze hold!
                else:
                    lift = 1.6 * (1.0 - (phase - 2.7) / 2.3)  # 2.3s controlled slow eccentric lowering
            else:
                lift = 0.0
            pose = _make_standing_pose(320.0, 440.0, arm_lift=lift)
            snap = tracker.update(ts, [pose], None, frame_width=640, frame_height=480, rgb=self.rgb)
            engine.step(snap, rgb=self.rgb, frame_width=640, frame_height=480, run_live_vlm=False)
        engine.flush()
        # Short 7s demo filtered out; slow-eccentric 28s set kept intact as 1 single set!
        self.assertEqual(len(engine.completed_sets), 1)
        self.assertEqual(engine.completed_sets[0].exercise_id, "0378")
        self.assertGreaterEqual(engine.completed_sets[0].work_sec, 24.0)

    def test_10_crowded_occlusion_jump_gate_and_hd_camera_crop(self):
        # 1) Camera-aligned 1280x720 HD far-field target crop preserves crisp legible dimensions
        hd_im = Image.new("RGB", (1280, 720), (35, 45, 55))
        # Target at x=800 (teal shirt), bystander at x=420 (dark black shirt)
        for y in range(260, 440):
            for x in range(760, 840):
                hd_im.putpixel((x, y), (30, 175, 195))
            for x in range(380, 460):
                hd_im.putpixel((x, y), (20, 20, 24))
        hd_rgb = hd_im.tobytes()

        jpg = render_target_context_jpeg(
            hd_rgb, 1280, 720, (745.0, 220.0, 110.0, 240.0), [(365.0, 220.0, 110.0, 240.0)]
        )
        self.assertGreater(len(jpg), 1200)
        import io
        crop_im = Image.open(io.BytesIO(jpg))
        self.assertGreaterEqual(max(crop_im.size), 340)
        self.assertLessEqual(max(crop_im.size), 512)

        # 2) Appearance-gated tracker refuses jumping from teal target to dark-shirt bystander
        tracker = TargetPersonTracker(require_face_lock=True)
        p_target = _make_standing_pose(800.0, 560.0)
        p_bystander = _make_standing_pose(420.0, 560.0)
        f_target = FaceDetection(bbox=(782.0, 265.0, 36.0, 36.0), score=0.92, label="target", similarity=0.88)
        snap0 = tracker.update(0.0, [p_target, p_bystander], [f_target], frame_width=1280, frame_height=720, rgb=hd_rgb)
        self.assertEqual(snap0.status, "locked_face")
        self.assertIsNotNone(snap0.target)
        self.assertAlmostEqual(snap0.target.center[0], 800.0, delta=25.0)

        # Target temporarily occluded; dark-shirt bystander walks closer to x=620 (within 0.22 diag!)
        p_passerby = _make_standing_pose(620.0, 560.0)
        hd_im2 = Image.new("RGB", (1280, 720), (35, 45, 55))
        for y in range(260, 440):
            for x in range(580, 660):
                hd_im2.putpixel((x, y), (20, 20, 24))
        snap_occ = tracker.update(0.25, [p_passerby], None, frame_width=1280, frame_height=720, rgb=hd_im2.tobytes())
        # Anti-hijack guard MUST NOT teleport locked target onto dark-shirt bystander!
        self.assertIsNone(snap_occ.target)

        # 3) Kinematic sudden-jump displacement gate prevents bystander flicker from stalling rest closure
        dip_item = self.catalog.get("0577")
        self.assertIsNotNone(dip_item)
        fake_vlm = _FakeClassifier([
            VisionClassification(is_exercising=True, exercise=dip_item, mode="rep", estimated_reps=8, confidence="high", reason="坐姿器械推胸"),
        ])
        engine = WorkoutMonitorEngine(
            self.catalog,
            fake_vlm,
            min_active_sec=2.0,
            rest_confirm_sec=5.0,
            min_set_duration_sec=5.0,
        )
        from pose_tracker import TrackedPerson, TrackingSnapshot
        # 0..9s active seated set at cx=800; 9..19s resting at cx=800 with sudden bystander jump
        # spikes to cx=460 (|dx|/1280 = 26.6% > 13%) every 2s -> MUST gate spikes & close set cleanly!
        for i in range(19 * 4):
            ts = i * 0.25
            if ts < 9.0:
                pose = _make_standing_pose(800.0, 560.0, arm_lift=0.5 + 0.5 * math.sin(ts * 4.5), squat_drop=80.0)
            else:
                jump_cx = 460.0 if (i % 8 == 0) else 800.0
                pose = _make_standing_pose(jump_cx, 560.0, arm_lift=0.0, squat_drop=80.0)
            tr = TrackedPerson(
                track_id=1,
                bbox=pose.bbox,
                score=0.9,
                keypoints=pose.keypoints,
                last_seen=ts,
                first_seen=0.0,
                role="target",
                identity_source="face",
            )
            snap = TrackingSnapshot(timestamp=ts, tracks=(tr,), target=tr, status="locked_face", bystander_count=3)
            engine.step(snap, rgb=hd_rgb, frame_width=1280, frame_height=720, run_live_vlm=False)

        self.assertGreaterEqual(engine.jump_gate_triggers, 4)
        self.assertEqual(engine.status(19.0).state, "resting")
        self.assertEqual(len(engine.completed_sets), 1)
        self.assertLessEqual(engine.completed_sets[0].work_sec, 10.5)

    def test_11_standalone_env_configuration(self):
        import os
        from workout_engine import OpenBmbVisionClassifier, resolve_map_api_key
        from workout_log import CoNestEventPusher, resolve_conest_connection

        keys_to_save = (
            "VLM_API_KEY",
            "MAP_API_KEY",
            "VLM_API_ENDPOINT",
            "VLM_CLASSIFY_MODEL",
            "VLM_SCOUT_MODEL",
            "CONEST_BASE_URL",
            "CONEST_DEVICE_TOKEN",
        )
        saved = {k: os.environ.get(k) for k in keys_to_save}
        try:
            for k in keys_to_save:
                os.environ.pop(k, None)

            # Standalone mode: missing CoNest files -> pusher gracefully unconfigured (no-op)
            with tempfile.TemporaryDirectory() as tmp:
                tp = Path(tmp)
                origin, auth = resolve_conest_connection(
                    pairing_file=tp / "missing_pairing.json",
                    config_file=tp / "missing_o5.json",
                    token_file=tp / "missing.token",
                )
                self.assertEqual((origin, auth), ("", ""))
                pusher = CoNestEventPusher(origin, auth)
                self.assertFalse(pusher.configured)
                self.assertFalse(pusher.push_event({"eventId": "noop"}))

            # Env-only VLM & CoNest configuration works without any board files
            os.environ["VLM_API_KEY"] = "test_key_placeholder"
            os.environ["VLM_API_ENDPOINT"] = "https://example.invalid/v1/chat/completions"
            os.environ["VLM_CLASSIFY_MODEL"] = "custom-vlm-35b"
            os.environ["VLM_SCOUT_MODEL"] = "custom-vlm-1b"
            os.environ["CONEST_BASE_URL"] = "http://127.0.0.1:18765/lan/events"
            os.environ["CONEST_DEVICE_TOKEN"] = "tok_demo_placeholder"

            self.assertEqual(resolve_map_api_key(key_file=Path("/nonexistent/map.key")), "test_key_placeholder")
            clf = OpenBmbVisionClassifier.from_env("test_key_placeholder")
            self.assertEqual(clf.endpoint, "https://example.invalid/v1/chat/completions")
            self.assertEqual(clf.classify_model, "custom-vlm-35b")
            self.assertEqual(clf.scout_model, "custom-vlm-1b")

            with tempfile.TemporaryDirectory() as tmp:
                tp = Path(tmp)
                origin2, auth2 = resolve_conest_connection(
                    pairing_file=tp / "missing_pairing.json",
                    config_file=tp / "missing_o5.json",
                    token_file=tp / "missing.token",
                )
                self.assertEqual(origin2, "http://127.0.0.1:18765")
                self.assertEqual(auth2, "Bearer tok_demo_placeholder")
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


if __name__ == "__main__":
    unittest.main(verbosity=2)
