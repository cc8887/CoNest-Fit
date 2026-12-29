"""Pure-vision 640x480 MaixCAM2 touch UI for CoNest Fit (zero voice UI, zero MaixPy imports).

Layout (640x480 landscape):
  - Left 400x412: Live camera feed with green target skeleton/bbox & dim gray bystander boxes
  - Right 240x412: Workout status card (state, active/last converged exercise, set timer,
                   inter-set rest stopwatch, per-exercise set tally)
  - Bottom 640x68: Touch action bar (`录入本人`, `清人脸`, `记录`, `新场次`, `退出`)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

from pose_tracker import SKELETON_EDGES, TrackingSnapshot
from workout_engine import EngineStatus

SCREEN_W = 640
SCREEN_H = 480
FEED_W = 400
FEED_H = 412
PANEL_X = FEED_W
PANEL_W = SCREEN_W - FEED_W
BAR_Y = 412

FONT_CANDIDATES = (
    "/maixapp/share/font/SourceHanSansCN-Regular.otf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/simhei.ttf",
)

STATE_LABELS = {
    "idle": ("待机观察", (148, 163, 184)),
    "active_pending": ("动作起势...", (250, 204, 21)),
    "exercising": ("正在练习", (52, 211, 153)),
    "resting": ("组间休息", (56, 189, 248)),
}

LOCK_LABELS = {
    "locked_face": ("人脸已锁定", (34, 197, 94)),
    "locked_pose": ("姿态持续追踪", (52, 211, 153)),
    "locked_single": ("单人追踪", (56, 189, 248)),
    "searching": ("寻人中...", (250, 204, 21)),
    "unenrolled": ("请先录入本人", (248, 113, 113)),
}


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in FONT_CANDIDATES:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _fmt_mmss(sec: float) -> str:
    total = max(0, int(round(sec)))
    return f"{total // 60:02d}:{total % 60:02d}"


@dataclass
class FitViewState:
    page: str = "live"  # "live" | "history"
    fps: float = 0.0
    conest_online: bool = False
    vlm_busy: bool = False
    toast: str = ""
    toast_until: float = 0.0
    summary: dict = field(default_factory=dict)


class FitnessPanel:
    """Stateless 640x480 touch panel renderer & hit-tester."""

    def __init__(self):
        self.f_xs = _load_font(13)
        self.f_sm = _load_font(15)
        self.f_md = _load_font(18)
        self.f_lg = _load_font(22)
        self.f_xl = _load_font(30)
        self._buttons: list[tuple[str, tuple[int, int, int, int]]] = [
            ("enroll", (8, BAR_Y + 10, 126, BAR_Y + 58)),
            ("clear_face", (134, BAR_Y + 10, 236, BAR_Y + 58)),
            ("toggle_page", (244, BAR_Y + 10, 366, BAR_Y + 58)),
            ("new_session", (374, BAR_Y + 10, 502, BAR_Y + 58)),
            ("exit", (510, BAR_Y + 10, 632, BAR_Y + 58)),
        ]

    def hit_test(self, x: int, y: int) -> str | None:
        for action, (x1, y1, x2, y2) in self._buttons:
            if x1 <= x <= x2 and y1 <= y <= y2:
                return action
        return None

    def render(
        self,
        *,
        frame_rgb: bytes | None,
        frame_w: int,
        frame_h: int,
        tracking: TrackingSnapshot | None,
        engine: EngineStatus,
        view: FitViewState,
        now: float,
    ) -> Image.Image:
        canvas = Image.new("RGB", (SCREEN_W, SCREEN_H), (13, 20, 26))
        draw = ImageDraw.Draw(canvas)

        if view.page == "history":
            self._draw_history_page(draw, view.summary)
        else:
            self._draw_live_feed(canvas, draw, frame_rgb, frame_w, frame_h, tracking, view)
            self._draw_side_panel(draw, tracking, engine, view)

        self._draw_bottom_bar(draw, view)
        if view.toast and now < view.toast_until:
            draw.rounded_rectangle((110, 12, 530, 52), radius=10, fill=(20, 42, 54), outline=(52, 211, 153), width=2)
            draw.text((126, 22), view.toast[:28], fill=(240, 253, 244), font=self.f_sm)
        return canvas

    def _draw_live_feed(
        self,
        canvas: Image.Image,
        draw: ImageDraw.Draw,
        frame_rgb: bytes | None,
        frame_w: int,
        frame_h: int,
        tracking: TrackingSnapshot | None,
        view: FitViewState,
    ) -> None:
        if frame_rgb and frame_w > 0 and frame_h > 0 and len(frame_rgb) == frame_w * frame_h * 3:
            cam_im = Image.frombytes("RGB", (frame_w, frame_h), frame_rgb)
            scale = min(FEED_W / frame_w, FEED_H / frame_h)
            nw, nh = max(1, int(frame_w * scale)), max(1, int(frame_h * scale))
            ox = (FEED_W - nw) // 2
            oy = (FEED_H - nh) // 2
            cam_im = cam_im.resize((nw, nh), Image.Resampling.BILINEAR)
            canvas.paste(cam_im, (ox, oy))

            if tracking is not None:
                target_id = tracking.target.track_id if tracking.target else -1
                for tr in tracking.tracks:
                    is_target = tr.track_id == target_id
                    color = (34, 235, 120) if is_target else (130, 145, 160)
                    bx, by, bw, bh = tr.bbox
                    x1, y1 = int(ox + bx * scale), int(oy + by * scale)
                    x2, y2 = int(ox + (bx + bw) * scale), int(oy + (by + bh) * scale)
                    draw.rectangle((x1, y1, x2, y2), outline=color, width=3 if is_target else 1)
                    tag = "本人" if is_target else ("旁人" if tr.role == "bystander" else "待核验")
                    draw.rectangle((x1, max(0, y1 - 18), min(FEED_W - 1, x1 + 52), y1), fill=(16, 120, 64) if is_target else (50, 60, 72))
                    draw.text((x1 + 4, max(0, y1 - 16)), tag, fill=(255, 255, 255), font=self.f_xs)
                    if is_target:
                        for i, j in SKELETON_EDGES:
                            p1, p2 = tr.keypoints[i], tr.keypoints[j]
                            if p1 is not None and p2 is not None:
                                draw.line(
                                    (int(ox + p1[0] * scale), int(oy + p1[1] * scale),
                                     int(ox + p2[0] * scale), int(oy + p2[1] * scale)),
                                    fill=(74, 222, 128),
                                    width=2,
                                )
        else:
            draw.rectangle((0, 0, FEED_W - 1, FEED_H - 1), fill=(18, 28, 36))
            draw.text((130, 190), "等待摄像头画面...", fill=(148, 163, 184), font=self.f_md)

        # Top-left HUD badge
        byst = tracking.bystander_count if tracking else 0
        hud = f"CoNest Fit  {view.fps:.0f}fps  旁人:{byst}"
        draw.rounded_rectangle((8, 8, 250, 34), radius=6, fill=(10, 18, 26))
        draw.text((14, 13), hud, fill=(226, 240, 244), font=self.f_xs)

    def _draw_side_panel(
        self,
        draw: ImageDraw.Draw,
        tracking: TrackingSnapshot | None,
        engine: EngineStatus,
        view: FitViewState,
    ) -> None:
        draw.rectangle((PANEL_X, 0, SCREEN_W - 1, BAR_Y - 1), fill=(17, 27, 36))
        draw.line((PANEL_X, 0, PANEL_X, BAR_Y), fill=(36, 54, 68), width=2)

        x = PANEL_X + 12
        # Target lock status pill
        lock_txt, lock_col = LOCK_LABELS.get(engine.target_status, ("寻人中", (250, 204, 21)))
        draw.rounded_rectangle((x, 10, SCREEN_W - 12, 38), radius=8, fill=(24, 38, 48), outline=lock_col, width=1)
        draw.text((x + 10, 15), lock_txt, fill=lock_col, font=self.f_sm)

        # Workout state + timer
        st_txt, st_col = STATE_LABELS.get(engine.state, ("待机", (148, 163, 184)))
        draw.text((x, 48), st_txt + (" · 识别中" if view.vlm_busy else ""), fill=st_col, font=self.f_md)

        timer_val = engine.current_set_elapsed_sec if engine.state in ("active_pending", "exercising") else engine.rest_elapsed_sec
        timer_lbl = "本组计时" if engine.state in ("active_pending", "exercising") else ("组间休息" if engine.state == "resting" else "待机")
        draw.text((x, 76), timer_lbl, fill=(148, 163, 184), font=self.f_xs)
        draw.text((x, 92), _fmt_mmss(timer_val), fill=(248, 250, 252), font=self.f_xl)

        # Active or latest converged exercise card
        draw.rounded_rectangle((x, 134, SCREEN_W - 12, 220), radius=8, fill=(22, 35, 46), outline=(42, 66, 82), width=1)
        if engine.current_exercise is not None:
            draw.text((x + 8, 140), "当前动作（收敛）", fill=(74, 222, 128), font=self.f_xs)
            draw.text((x + 8, 160), engine.current_exercise.name_zh[:11], fill=(255, 255, 255), font=self.f_md)
            draw.text((x + 8, 188), f"{engine.current_exercise.equipment_zh} · {engine.current_exercise.body_part_zh}", fill=(148, 163, 184), font=self.f_xs)
        elif engine.last_completed is not None:
            lc = engine.last_completed
            draw.text((x + 8, 140), f"上一组 {lc.local_start}-{lc.local_end}", fill=(148, 163, 184), font=self.f_xs)
            draw.text((x + 8, 160), lc.exercise_name_zh[:11], fill=(226, 232, 240), font=self.f_md)
            draw.text((x + 8, 188), f"{lc.work_sec:.0f}秒" + (f" · 约{lc.reps}次" if lc.reps else ""), fill=(56, 189, 248), font=self.f_xs)
        else:
            draw.text((x + 8, 148), "等待开始练习", fill=(148, 163, 184), font=self.f_sm)
            draw.text((x + 8, 174), "自动识别动作与组数", fill=(100, 116, 139), font=self.f_xs)

        # Per-exercise set tally (top 4 exercises today)
        ex_list = (view.summary.get("exercises") or [])[:4]
        draw.text((x, 232), f"本场动作汇总（共 {view.summary.get('totalSets', 0)} 组）", fill=(148, 163, 184), font=self.f_xs)
        y = 254
        if not ex_list:
            draw.text((x, y), "暂无已完成组", fill=(100, 116, 139), font=self.f_xs)
        else:
            for item in ex_list:
                name = str(item.get("nameZh") or "")[:9]
                cnt = int(item.get("setsCount") or 0)
                sec = float(item.get("totalWorkSec") or 0.0)
                draw.rounded_rectangle((x, y, SCREEN_W - 12, y + 32), radius=6, fill=(21, 33, 44))
                draw.text((x + 8, y + 7), name, fill=(241, 245, 249), font=self.f_xs)
                draw.text((SCREEN_W - 86, y + 7), f"{cnt}组 {sec:.0f}s", fill=(52, 211, 153), font=self.f_xs)
                y += 37

    def _draw_history_page(self, draw: ImageDraw.Draw, summary: dict) -> None:
        draw.text((16, 12), f"本场训练节奏明细 · 共 {summary.get('totalSets', 0)} 组", fill=(248, 250, 252), font=self.f_lg)
        avg_rest = summary.get("avgRestSec")
        sub = f"累计做功 {summary.get('totalWorkSec', 0)}s   平均组间休息 {avg_rest}s" if avg_rest is not None else f"累计做功 {summary.get('totalWorkSec', 0)}s"
        draw.text((16, 44), sub, fill=(148, 163, 184), font=self.f_sm)

        y = 74
        exercises = summary.get("exercises") or []
        if not exercises:
            draw.text((220, 200), "本场尚无记录的训练组", fill=(148, 163, 184), font=self.f_md)
            return

        for ex in exercises[:6]:
            draw.rounded_rectangle((16, y, SCREEN_W - 16, y + 50), radius=8, fill=(20, 32, 42), outline=(36, 54, 68))
            title = f"{ex['nameZh']}（{ex['equipmentZh']}）"
            draw.text((26, y + 6), title[:22], fill=(248, 250, 252), font=self.f_sm)
            draw.text((440, y + 6), f"{ex['setsCount']} 组 · {ex['totalWorkSec']}s", fill=(52, 211, 153), font=self.f_sm)
            spans = " | ".join(
                f"#{s['setNumber']} {s['localStart']}({s['workSec']:.0f}s"
                + (f",休{s['restBeforeSec']:.0f}s)" if s.get("restBeforeSec") is not None else ")")
                for s in (ex.get("sets") or [])[-3:]
            )
            draw.text((26, y + 28), spans[:66], fill=(148, 163, 184), font=self.f_xs)
            y += 55

    def _draw_bottom_bar(self, draw: ImageDraw.Draw, view: FitViewState) -> None:
        draw.rectangle((0, BAR_Y, SCREEN_W - 1, SCREEN_H - 1), fill=(11, 17, 23))
        draw.line((0, BAR_Y, SCREEN_W, BAR_Y), fill=(36, 54, 68), width=2)
        labels = {
            "enroll": ("录入本人", (22, 101, 52)),
            "clear_face": ("清人脸", (51, 65, 85)),
            "toggle_page": ("返回画面" if view.page == "history" else "训练记录", (30, 58, 95)),
            "new_session": ("新场次", (51, 65, 85)),
            "exit": ("退出", (127, 29, 29)),
        }
        for action, (x1, y1, x2, y2) in self._buttons:
            txt, fill = labels[action]
            draw.rounded_rectangle((x1, y1, x2, y2), radius=8, fill=fill)
            tw = len(txt) * 15
            draw.text((x1 + max(8, (x2 - x1 - tw) // 2), y1 + 14), txt, fill=(248, 250, 252), font=self.f_sm)
