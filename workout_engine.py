"""Hybrid Pose-kinematics + OpenBMB Vision exercise & set-timing engine (CoNest Fit).

Pipeline architecture:
  - Stage 1 (Edge Pose Kinematics, 0 Token, 8-15 FPS):
      Monitors ONLY the locked target person's 17 COCO keypoints. Distinguishes
      active exercise (dynamic cyclical motion OR static isometric holds like plank)
      from resting, standing idle, or casually walking across the gym. Accurately
      tracks set start/end timestamps, inter-set rest intervals, posture regime
      switches, and rep cadence.
  - Stage 2 (OpenBMB Vision Convergence, `MiniCPM-V-4.7-1B` + `MiniCPM-V-4.7-35B-A3B`):
      Annotates sampled context frames with a bright GREEN `TARGET` box around ONLY
      the locked target person (dimming gym bystanders outside the target region),
      verifies `is_exercising` (rejecting phone checking / plate loading / chatting),
      and converges the active exercise to a canonical entry in the `one-more-rep`
      catalog.

Zero MaixPy imports; stdlib + Pillow only. Never prints, logs, or persists API keys.
"""
from __future__ import annotations

import base64
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Callable, Protocol
import urllib.error
import urllib.request
from PIL import Image, ImageDraw, ImageEnhance

from exercise_catalog import ExerciseCatalog, ExerciseItem
from pose_tracker import (
    BBox,
    KP_L_ANKLE,
    KP_L_ELBOW,
    KP_L_HIP,
    KP_L_KNEE,
    KP_L_SHOULDER,
    KP_L_WRIST,
    KP_R_ANKLE,
    KP_R_ELBOW,
    KP_R_HIP,
    KP_R_KNEE,
    KP_R_SHOULDER,
    KP_R_WRIST,
    Point,
    TrackedPerson,
    TrackingSnapshot,
)

DEFAULT_DATA_DIR = Path(os.environ.get("CONEST_FIT_DATA_DIR", "/var/lib/conest-cam"))
DEFAULT_MAP_KEY_FILE = DEFAULT_DATA_DIR / "map.key"
DEFAULT_OPENBMB_ENDPOINT = "https://api.modelbest.cn/v1/chat/completions"
DEFAULT_SCOUT_MODEL = "MiniCPM-V-4.7-1B"
DEFAULT_CLASSIFY_MODEL = "MiniCPM-V-4.7-35B-A3B"

_CTRL_RE = re.compile(r"[\x00-\x1f\x7f\u202a-\u202e\u2066-\u2069]+")


def resolve_map_api_key(*, key_file: Path = DEFAULT_MAP_KEY_FILE) -> str:
    """Resolve VLM API key strictly in memory; never logs or echoes it."""
    for env_name in ("VLM_API_KEY", "MAP_API_KEY"):
        env_key = os.environ.get(env_name, "").strip()
        if env_key and not any(ch.isspace() for ch in env_key):
            return env_key
    env_file = (
        os.environ.get("VLM_API_KEY_FILE", "").strip()
        or os.environ.get("CONEST_MAP_API_KEY_FILE", "").strip()
    )
    candidates = [Path(env_file)] if env_file else []
    candidates.extend([
        Path(key_file),
        Path.home() / ".config" / "conest" / "map.key",
    ])
    for p in candidates:
        try:
            if p.is_file():
                tok = p.read_text(encoding="utf-8").strip()
                if tok and not any(ch.isspace() for ch in tok):
                    return tok
        except OSError:
            pass
    return ""


def _clean_text(raw: object, max_chars: int = 160) -> str:
    if not isinstance(raw, str):
        return ""
    cleaned = _CTRL_RE.sub(" ", raw).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    if any(tok in cleaned for tok in ("Bearer ", "sk-", "apiKey")):
        return ""
    return cleaned[:max_chars]


def _strip_json_fence(raw: str) -> str:
    trimmed = raw.strip()
    m = re.match(r"^```(?:json)?\s*([\s\S]*?)\s*```$", trimmed, re.IGNORECASE)
    if m:
        return m.group(1).strip()
    first = trimmed.find("{")
    last = trimmed.rfind("}")
    if first >= 0 and last > first:
        return trimmed[first : last + 1]
    return trimmed


def _angle_deg(a: Point, b: Point, c: Point) -> float | None:
    if a is None or b is None or c is None:
        return None
    v1x, v1y = a[0] - b[0], a[1] - b[1]
    v2x, v2y = c[0] - b[0], c[1] - b[1]
    n1 = math.hypot(v1x, v1y)
    n2 = math.hypot(v2x, v2y)
    if n1 < 1e-3 or n2 < 1e-3:
        return None
    cos_v = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (n1 * n2)))
    return math.degrees(math.acos(cos_v))


def _midpoint(a: Point, b: Point) -> Point:
    if a is not None and b is not None:
        return ((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5)
    return a if a is not None else b


@dataclass(frozen=True)
class PoseMetrics:
    timestamp: float
    posture_regime: str       # "upright" | "inclined" | "horizontal"
    torso_angle_deg: float    # 0 = vertical, 90 = horizontal
    limb_velocity: float      # normalized keypoint speed (bbox-lengths / sec)
    body_excursion: float     # rolling 1.6s normalized joint range
    translation_speed: float  # bbox center drift (frame-widths / sec)
    isometric_hold: bool
    kinematic_active: bool
    jump_gated: bool = False
    joint_signals: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class SampledFrame:
    timestamp: float
    rel_sec: float
    jpeg_bytes: bytes


@dataclass(frozen=True)
class VisionClassification:
    is_exercising: bool
    exercise: ExerciseItem | None
    mode: str = "rep"
    estimated_reps: int | None = None
    confidence: str = "medium"
    reason: str = ""
    raw_suggested_zh: str = ""
    raw_suggested_en: str = ""
    model: str = DEFAULT_CLASSIFY_MODEL
    latency_sec: float = 0.0


@dataclass(frozen=True)
class CompletedSet:
    set_id: str
    exercise_id: str
    exercise_name_zh: str
    exercise_name_en: str
    body_part_zh: str
    equipment_zh: str
    mode: str
    started_at: float
    ended_at: float
    work_sec: float
    rest_before_sec: float | None
    reps: int | None
    cadence_spm: float | None
    confidence: str
    reason: str
    target_person: str = "target"
    started_iso: str = ""
    ended_iso: str = ""
    local_start: str = ""
    local_end: str = ""


class VisionClassifierProtocol(Protocol):
    def classify_clip(
        self,
        frames: list[SampledFrame],
        catalog: ExerciseCatalog,
        *,
        posture_hint: str = "",
        priority_ids: list[str] | None = None,
        use_scout_gate: bool = False,
    ) -> VisionClassification: ...


def render_target_context_jpeg(
    rgb: bytes,
    width: int,
    height: int,
    target_bbox: BBox,
    bystander_bboxes: list[BBox] | None = None,
    *,
    out_max_dim: int = 512,
    quality: int = 80,
) -> bytes:
    """Create a context-preserving JPEG highlighting ONLY the target person in a green box.

    Aligned with native MaixCAM2 camera resolution (e.g., 1280x720): crops tightly around the
    target while keeping 1.85x surrounding equipment (barbell, bench, cables) crisp and dimming
    non-overlapping bystanders so the VLM never confuses another gym-goer's workout with the target.
    """
    im = Image.frombytes("RGB", (width, height), rgb)
    tx, ty, tw, th = target_bbox
    tx1, ty1 = max(0, int(tx)), max(0, int(ty))
    tx2, ty2 = min(width, int(tx + tw)), min(height, int(ty + th))

    # Dim explicit bystander bboxes slightly if they don't overlap the target
    if bystander_bboxes:
        dimmed = ImageEnhance.Brightness(im).enhance(0.32)
        for bx, by, bw, bh in bystander_bboxes:
            bx1, by1 = max(0, int(bx)), max(0, int(by))
            bx2, by2 = min(width, int(bx + bw)), min(height, int(by + bh))
            # Avoid dimming pixels inside the target's own bbox
            ix1, iy1 = max(tx1, bx1), max(ty1, by1)
            ix2, iy2 = min(tx2, bx2), min(ty2, by2)
            overlap_area = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            b_area = max(1, (bx2 - bx1) * (by2 - by1))
            if overlap_area / b_area < 0.25 and bx2 > bx1 and by2 > by1:
                im.paste(dimmed.crop((bx1, by1, bx2, by2)), (bx1, by1))

    # Draw crisp green box around the locked target person (scaled for HD frames)
    draw = ImageDraw.Draw(im)
    box_w = max(3, int(round(max(width, height) / 260.0)))
    draw.rectangle((tx1, ty1, max(tx1 + 1, tx2 - 1), max(ty1 + 1, ty2 - 1)), outline=(34, 235, 120), width=box_w)
    badge_h = 18
    badge_y = max(0, ty1 - badge_h)
    draw.rectangle((tx1, badge_y, min(width, tx1 + 66), badge_y + badge_h), fill=(16, 160, 80))
    draw.text((tx1 + 5, badge_y + 3), "TARGET", fill=(255, 255, 255))

    # Context-preserving crop around target (keep equipment & floor visible, exclude far bystanders)
    cx, cy = (tx1 + tx2) * 0.5, (ty1 + ty2) * 0.5
    min_crop_w = min(320.0, max(220.0, width * 0.28))
    min_crop_h = min(320.0, max(220.0, height * 0.40))
    crop_w = max(tw * 1.85, th * 1.15, min_crop_w)
    crop_h = max(th * 1.45, tw * 1.15, min_crop_h)
    cx1 = max(0, int(cx - crop_w * 0.5))
    cy1 = max(0, int(cy - crop_h * 0.5))
    cx2 = min(width, int(cx + crop_w * 0.5))
    cy2 = min(height, int(cy + crop_h * 0.5))
    if cx2 - cx1 >= 80 and cy2 - cy1 >= 80:
        im = im.crop((cx1, cy1, cx2, cy2))

    # Resize down to max dimension (or gently upscale tiny far-field crops to keep thin barbells legible)
    cur_max = max(1, max(im.width, im.height))
    if cur_max > out_max_dim:
        scale = out_max_dim / cur_max
        im = im.resize((max(16, int(im.width * scale)), max(16, int(im.height * scale))), Image.Resampling.BILINEAR)
    elif cur_max < 384:
        up_scale = min(1.35, 416.0 / cur_max)
        im = im.resize((max(16, int(im.width * up_scale)), max(16, int(im.height * up_scale))), Image.Resampling.BICUBIC)

    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


class OpenBmbVisionClassifier:
    """OpenBMB MAP client (`MiniCPM-V-4.7-1B` fast gate + `MiniCPM-V-4.7-35B-A3B` convergence)."""

    def __init__(
        self,
        api_key: str,
        *,
        endpoint: str = DEFAULT_OPENBMB_ENDPOINT,
        scout_model: str = DEFAULT_SCOUT_MODEL,
        classify_model: str = DEFAULT_CLASSIFY_MODEL,
        timeout: float = 45.0,
    ):
        self._api_key = api_key.strip()
        self.endpoint = endpoint.strip()
        self.scout_model = scout_model
        self.classify_model = classify_model
        self.timeout = timeout

    @classmethod
    def from_env(cls, api_key: str, *, timeout: float = 45.0) -> "OpenBmbVisionClassifier":
        """Construct classifier using optional VLM_API_ENDPOINT / VLM_*_MODEL env overrides."""
        endpoint = (
            os.environ.get("VLM_API_ENDPOINT", "").strip()
            or os.environ.get("OPENBMB_ENDPOINT", "").strip()
            or DEFAULT_OPENBMB_ENDPOINT
        )
        classify_model = os.environ.get("VLM_CLASSIFY_MODEL", "").strip() or DEFAULT_CLASSIFY_MODEL
        scout_model = os.environ.get("VLM_SCOUT_MODEL", "").strip() or DEFAULT_SCOUT_MODEL
        return cls(
            api_key,
            endpoint=endpoint,
            scout_model=scout_model,
            classify_model=classify_model,
            timeout=timeout,
        )

    def _call_chat(self, model: str, content: list[dict], max_tokens: int = 320) -> str:
        if not self._api_key:
            raise RuntimeError("Missing OpenBMB MAP API key")
        payload = {
            "model": model,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": content}],
        }
        req = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self._api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        choices = body.get("choices") or []
        if not choices:
            return ""
        msg = choices[0].get("message") or {}
        return str(msg.get("content") or "")

    def _scout_is_exercising(self, frames: list[SampledFrame]) -> bool:
        pick = frames if len(frames) <= 3 else [frames[0], frames[len(frames) // 2], frames[-1]]
        content: list[dict] = [{
            "type": "text",
            "text": (
                "仅观察绿色方框（标注 TARGET）内的人物，忽略框外任何其他健身房人员。"
                "判断绿色框内目标人此刻是否正在进行正式的力量或有氧训练动作（包含慢速离心控制、顶峰静力停顿或平板支撑）。"
                "若为以下任意情况必须填 false：泡沫轴滚动/瑜伽垫拉伸/持木棍或PVC杆体侧屈及绕肩热身/轻弹力带松肩热身、"
                "单次弯腰拾取或放下哑铃/杠铃片、仅持哑铃垂放静止准备、站/坐着休息、走动、看手机、喝水、擦汗、揉肩或对着镜头比划讲解。"
                '仅返回严格JSON：{"is_exercising": true/false}'
            ),
        }]
        for fr in pick:
            b64 = base64.b64encode(fr.jpeg_bytes).decode("ascii")
            content.append({"type": "text", "text": f"[t={fr.rel_sec:.1f}s]"})
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
        raw = self._call_chat(self.scout_model, content, max_tokens=64)
        parsed = json.loads(_strip_json_fence(raw))
        return bool(parsed.get("is_exercising"))

    def classify_clip(
        self,
        frames: list[SampledFrame],
        catalog: ExerciseCatalog,
        *,
        posture_hint: str = "",
        priority_ids: list[str] | None = None,
        use_scout_gate: bool = False,
    ) -> VisionClassification:
        t0 = time.monotonic()
        if not frames:
            return VisionClassification(is_exercising=False, exercise=None, reason="empty_clip")

        if use_scout_gate:
            try:
                if not self._scout_is_exercising(frames):
                    return VisionClassification(
                        is_exercising=False,
                        exercise=None,
                        confidence="high",
                        reason="L1哨兵判定目标人未在练习",
                        model=self.scout_model,
                        latency_sec=round(time.monotonic() - t0, 2),
                    )
            except Exception:
                # Fall through to 35B on transient 1B error
                pass

        # Evenly sample up to 8 frames across the active set
        max_frames = 8
        if len(frames) > max_frames:
            idxs = [int(round(i * (len(frames) - 1) / (max_frames - 1))) for i in range(max_frames)]
            chosen = [frames[i] for i in idxs]
        else:
            chosen = list(frames)

        catalog_text = catalog.format_prompt_catalog(priority_ids=priority_ids, posture_hint=posture_hint)
        prompt = (
            "以上是一段健身监控连续关键帧（每帧前标注了相对秒数 [t=X.Xs]）。\n"
            "【核心指令】\n"
            "1) 只观察画面中**绿色方框（标注 TARGET）内**的目标人物，完全忽略绿色框外或变暗区域的其他人。\n"
            "2) 先严格判断目标人是否正在执行**正式的力量或有氧训练组**（is_exercising）：\n"
            "   - **必须填 false 的情况（一律排除，不要强行匹配动作库）**：\n"
            "     a) 热身/放松/拉伸类：泡沫轴滚动、胸椎伸展、垫上拉伸、侧卧开肩绕环、持木棍/PVC杆/空杆做体侧屈或绕肩热身、轻弹力带松肩、甩臂静态拉伸；\n"
            "     b) 准备/收尾/单次拿放：单次弯腰拾取或放下哑铃/杠铃、搬动卧推凳、挂卸杠铃片、仅手持哑铃垂放体侧或放腿上尚未发力；\n"
            "     c) 休息与非训练行为：坐/站着休息、走动、看手机、喝水、擦汗、揉肩、叉腰、整理衣物、或对着镜头比划讲解仅做 1 下示范。\n"
            "   - **填 true 的情况**：跨多帧能清晰看到**持续的正式训练动作**（包括慢速离心控制、顶峰短暂停顿的连续多次重复，或标准平板支撑等核心静力支撑）。\n"
            "   - 特别防误判：严禁把弯腰拿/放哑铃误判为 `0300 哑铃硬拉` 或 `0032 杠铃硬拉`；判定硬拉必须看到至少 2~3 次连续且有节奏的屈髋下放与起身拉起！\n"
            "3) 如果 is_exercising 为 true，请从下方动作库中**收敛并选择最匹配的 4 位动作 ID（exercise_id）**；"
            "若核心表未收录，exercise_id 填 \"other\"，并准确填写 suggested_name_zh、suggested_name_en、equipment 与 body_part。\n"
            "4) 常见易混动作与等效名词精准对照（务必严格按发力轨迹区分）：\n"
            "   - **`0378` 哑铃后飞鸟**（等效：俯身哑铃反向飞鸟 / 坐姿俯身飞鸟 / 俯身哑铃后束飞鸟 / 俯身侧平举 / 反向飞鸟 / rear delt fly / bent-over reverse fly）：坐姿或站姿躯干明显前倾俯身，**双臂微屈肘向身体左右两侧大弧线外展打开**（练三角肌后束）；\n"
            "   - **`0293` 哑铃俯身划船**（等效：俯身双臂划船 / 俯身拉背 / bent-over dumbbell row）：躯干前倾俯身，**双臂贴近身体两侧、屈肘沿竖直/后上方提拉至腰髋旁**（手肘贴身向后顶，不向左右大张开，练背）；\n"
            "   - **`0405` 哑铃坐姿肩推**（等效：坐姿推举 / 哑铃推肩 / 阿诺德推举 / seated dumbbell shoulder press）：坐姿双手**各持一只哑铃**从肩旁/耳侧**垂直向上推举过头顶**；\n"
            "   - **`2188` 哑铃坐姿肱三头肌伸展**（等效：坐姿哑铃颈后臂屈伸 / 坐姿过头臂屈伸 / seated overhead triceps extension）：坐姿双手**共持一只哑铃置于脑后**，上臂贴近耳侧固定、肘部朝上，仅前臂向上伸直下放（练三头，注意勿与 0405 坐姿肩推混淆）；\n"
            "   - **`0592`/`0372`/`0070` 牧师凳弯举**（等效：器械牧师凳弯举 / 牧师椅弯举 / 坐姿二头弯举机 / preacher curl）：坐姿将**双上臂靠在斜托垫（牧师凳/弯举机）上**屈肘弯举（器械选 0592，哑铃选 0372，杠铃/曲杆选 0070）；\n"
            "   - **`0334` 哑铃侧平举**（等效：站姿/坐姿侧平举 / 哑铃飞鸟平举 / 中束平举 / dumbbell lateral raise）：躯干基本直立，**双臂向身体左右两侧平展抬起至肩高**（允许慢速离心慢放与顶峰短停）；\n"
            "   - **`0310` 哑铃前平举**（等效：双臂/交替哑铃前平举 / 前束平举 / dumbbell front raise）：躯干直立，双臂向**身体正前方**抬起至肩高；\n"
            "   - **`0294` 哑铃肱二头肌弯举**（等效：哑铃弯举 / 二头弯举 / 锤式弯举 `0313` / bicep curl）：上臂贴紧体侧，仅前臂**向前上方屈肘弯举**；\n"
            "   - **`0025`/`0289` 杠铃/哑铃卧推**（平板推胸 / bench press）；**`0043`/`0514` 杠铃/自重深蹲**（深蹲 / squat）；**`0032`/`0085` 杠铃硬拉/罗马尼亚硬拉**（传统硬拉 / RDL）；**`0662`/`3211` 标准/跪姿俯卧撑**（伏地挺身 / push-up）；**`0464`/`3665` 平板支撑**（棒式撑体 / plank）；**`0630` 登山者**（登山跑 / mountain climber）；**`3224` 开合跳**（jumping jack）；**`0150` 绳索高位下拉**；**`0861` 绳索坐姿划船**；**`0203` 绳索面拉**；**`0241` 绳索三头下压**。\n"
            "5) mode 填 \"rep\"（周期计次动作，含慢放离心）或 \"hold\"（静力保持动作）；estimated_reps 估算本片段内完整重复次数（hold 填 null）。\n\n"
            "=== 动作库（源自 one-more-rep，括号内为等效别名）===\n"
            f"{catalog_text}\n\n"
            '仅返回严格JSON：{"is_exercising": true/false, "exercise_id": "4位ID或other", '
            '"suggested_name_zh": "中文动作名", "suggested_name_en": "english exercise name", '
            '"equipment": "器械英文或中文", "body_part": "部位", "mode": "rep|hold", '
            '"estimated_reps": 整数或null, "confidence": "high|medium|low", "reason": "一句话客观依据"}'
        )

        content: list[dict] = []
        for fr in chosen:
            b64 = base64.b64encode(fr.jpeg_bytes).decode("ascii")
            content.append({"type": "text", "text": f"[t={fr.rel_sec:.1f}s]"})
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
        content.append({"type": "text", "text": prompt})

        raw = self._call_chat(self.classify_model, content, max_tokens=360)
        parsed = json.loads(_strip_json_fence(raw))
        is_ex = bool(parsed.get("is_exercising"))
        conf = str(parsed.get("confidence") or "medium").lower()
        if conf not in ("high", "medium", "low"):
            conf = "medium"
        reason = _clean_text(parsed.get("reason") or "", 140)
        sug_zh = _clean_text(parsed.get("suggested_name_zh") or "", 60)
        sug_en = _clean_text(parsed.get("suggested_name_en") or "", 80)

        if not is_ex:
            return VisionClassification(
                is_exercising=False,
                exercise=None,
                confidence=conf,
                reason=reason or "目标人处于休息或非训练状态",
                raw_suggested_zh=sug_zh,
                raw_suggested_en=sug_en,
                model=self.classify_model,
                latency_sec=round(time.monotonic() - t0, 2),
            )

        converged = catalog.converge(
            exercise_id=str(parsed.get("exercise_id") or ""),
            suggested_name_zh=sug_zh,
            suggested_name_en=sug_en,
            equipment=str(parsed.get("equipment") or ""),
            body_part=str(parsed.get("body_part") or ""),
            posture_hint=posture_hint,
        )
        mode = str(parsed.get("mode") or (converged.mode if converged else "rep")).lower()
        if mode not in ("rep", "hold"):
            mode = converged.mode if converged else "rep"
        est_reps = parsed.get("estimated_reps")
        reps_int = int(est_reps) if isinstance(est_reps, (int, float)) and not isinstance(est_reps, bool) and est_reps > 0 else None
        if mode == "hold":
            reps_int = None

        return VisionClassification(
            is_exercising=converged is not None,
            exercise=converged,
            mode=mode,
            estimated_reps=reps_int,
            confidence=conf,
            reason=reason,
            raw_suggested_zh=sug_zh,
            raw_suggested_en=sug_en,
            model=self.classify_model,
            latency_sec=round(time.monotonic() - t0, 2),
        )


def estimate_reps_from_signal(samples: list[tuple[float, float]], min_rep_sec: float = 0.45, min_prominence: float = 0.08) -> tuple[int, float | None]:
    """Simple smoothed peak/valley counter for rep cadence cross-checking."""
    if len(samples) < 6:
        return 0, None
    vals = [v for _, v in samples]
    # 3-point moving average
    smooth = [
        (vals[max(0, i - 1)] + vals[i] + vals[min(len(vals) - 1, i + 1)]) / 3.0
        for i in range(len(vals))
    ]
    lo, hi = min(smooth), max(smooth)
    span = hi - lo
    if span < min_prominence:
        return 0, None

    high_th = lo + span * 0.65
    low_th = lo + span * 0.35
    state = "mid"
    rep_times: list[float] = []
    for (ts, _), val in zip(samples, smooth):
        if state != "high" and val >= high_th:
            if state == "low":
                if not rep_times or (ts - rep_times[-1]) >= min_rep_sec:
                    rep_times.append(ts)
            state = "high"
        elif state != "low" and val <= low_th:
            state = "low"

    count = len(rep_times)
    cadence = None
    if count >= 2:
        dt = rep_times[-1] - rep_times[0]
        if dt > 0.5:
            cadence = round((count - 1) * 60.0 / dt, 1)
    return count, cadence


@dataclass
class EngineStatus:
    state: str = "idle"            # "idle" | "active_pending" | "exercising" | "resting"
    target_status: str = "searching"
    current_exercise: ExerciseItem | None = None
    current_set_elapsed_sec: float = 0.0
    rest_elapsed_sec: float = 0.0
    posture_regime: str = "upright"
    kinematic_active: bool = False
    limb_velocity: float = 0.0
    body_excursion: float = 0.0
    last_completed: CompletedSet | None = None
    last_rejected_reason: str = ""
    total_sets: int = 0
    vlm_calls: int = 0


class WorkoutMonitorEngine:
    """Real-time set segmentation, exercise classification, and tempo tracking state machine."""

    def __init__(
        self,
        catalog: ExerciseCatalog,
        classifier: VisionClassifierProtocol | None = None,
        *,
        min_active_sec: float = 3.0,
        rest_confirm_sec: float = 8.0,
        min_set_duration_sec: float = 12.0,
        live_classify_after_sec: float = 5.0,
        frame_sample_interval_sec: float = 0.5,
        max_clip_frames: int = 240,
        motion_velocity_th: float = 0.26,
        motion_excursion_th: float = 0.17,
        walk_drift_th: float = 0.16,
        rest_duty_threshold: float = 0.28,
        long_set_heartbeat_sec: float = 75.0,
        max_jump_center_ratio: float = 0.13,
        max_jump_scale_ratio: float = 2.15,
        use_scout_gate: bool = False,
        priority_ids: list[str] | None = None,
        on_set_completed: Callable[[CompletedSet], None] | None = None,
        background_submit: Callable[[Callable[[], None]], None] | None = None,
    ):
        self.catalog = catalog
        self.classifier = classifier
        self.min_active_sec = min_active_sec
        self.rest_confirm_sec = rest_confirm_sec
        self.min_set_duration_sec = min_set_duration_sec
        self.live_classify_after_sec = live_classify_after_sec
        self.frame_sample_interval_sec = frame_sample_interval_sec
        self.max_clip_frames = max_clip_frames
        self.motion_velocity_th = motion_velocity_th
        self.motion_excursion_th = motion_excursion_th
        self.walk_drift_th = walk_drift_th
        self.rest_duty_threshold = rest_duty_threshold
        self.long_set_heartbeat_sec = long_set_heartbeat_sec
        self.max_jump_center_ratio = max_jump_center_ratio
        self.max_jump_scale_ratio = max_jump_scale_ratio
        self.use_scout_gate = use_scout_gate
        self.priority_ids = list(priority_ids or [])
        self.on_set_completed = on_set_completed
        self.background_submit = background_submit

        # Rolling kinematics state for the locked target only
        self._prev_kps: tuple[Point, ...] | None = None
        self._prev_center: tuple[float, float] | None = None
        self._prev_bbox: BBox | None = None
        self._prev_track_id: int | None = None
        self._prev_ts: float | None = None
        self._joint_window: deque[tuple[float, dict[str, float]]] = deque(maxlen=40)
        self._recent_active: deque[tuple[float, bool]] = deque(maxlen=120)
        self._last_heartbeat_ts: float = 0.0
        self.jump_gate_triggers: int = 0

        # Active set state
        self._state = "idle"  # idle | active_pending | exercising | resting
        self._set_start_ts: float = 0.0
        self._last_active_ts: float = 0.0
        self._inactive_since_ts: float = 0.0
        self._last_completed_end_ts: float | None = None
        self._active_frames: deque[SampledFrame] = deque(maxlen=max_clip_frames)
        self._active_signals: dict[str, list[tuple[float, float]]] = {}
        self._last_frame_sample_ts: float = -1e9
        self._active_posture_counts: dict[str, int] = {}
        self._regime_switch_since: float = 0.0
        self._dominant_regime: str = ""
        self._live_classification: VisionClassification | None = None
        self._live_classified: bool = False

        self.completed_sets: list[CompletedSet] = []
        self.vlm_calls: int = 0
        self.last_rejected_reason: str = ""
        self._last_metrics: PoseMetrics | None = None
        self._last_target_status: str = "searching"
        self._set_seq = 0

    def _compute_metrics(
        self,
        ts: float,
        target: TrackedPerson,
        frame_width: int,
        frame_height: int,
    ) -> PoseMetrics:
        kps = target.keypoints
        bx, by, bw, bh = target.bbox
        scale = max(40.0, float(frame_height) * 0.08, max(bw, bh))
        cx, cy = target.center

        # Torso orientation (0 deg = upright vertical, 90 deg = horizontal floor/bench)
        sh_mid = _midpoint(kps[KP_L_SHOULDER], kps[KP_R_SHOULDER])
        hip_mid = _midpoint(kps[KP_L_HIP], kps[KP_R_HIP])
        if sh_mid is not None and hip_mid is not None:
            dx = abs(sh_mid[0] - hip_mid[0])
            dy = abs(sh_mid[1] - hip_mid[1])
            torso_angle = math.degrees(math.atan2(dx, max(1e-3, dy)))
        else:
            # Fallback to bbox aspect ratio when shoulders/hips occluded
            torso_angle = 75.0 if bw > bh * 1.25 else 15.0

        if torso_angle >= 55.0:
            regime = "horizontal"
        elif torso_angle >= 32.0:
            regime = "inclined"
        else:
            regime = "upright"

        # Crowded-occlusion sudden-jump displacement gate:
        # When foreground bystanders cross an occluded seated target and cause a sudden
        # single-frame center teleport or abrupt track/scale jump, reset the rolling excursion
        # window and suppress kinematic activation so bystander jitter never stalls rest closure.
        if self._prev_center is not None and self._prev_ts is not None:
            dt_jump = ts - self._prev_ts
            if 0.0 < dt_jump <= 1.5:
                dx_ratio = abs(cx - self._prev_center[0]) / max(1.0, float(frame_width))
                dy_ratio = abs(cy - self._prev_center[1]) / max(1.0, float(frame_height))
                track_switched = (self._prev_track_id is not None and target.track_id != self._prev_track_id)
                scale_jump = False
                if self._prev_bbox is not None:
                    pw0, ph0 = max(1.0, self._prev_bbox[2]), max(1.0, self._prev_bbox[3])
                    scale_jump = (
                        max(bw / pw0, pw0 / bw) >= self.max_jump_scale_ratio
                        or max(bh / ph0, ph0 / bh) >= self.max_jump_scale_ratio
                    )
                if (
                    dx_ratio >= self.max_jump_center_ratio
                    or (track_switched and (dx_ratio >= self.max_jump_center_ratio * 0.55 or dy_ratio >= 0.16))
                    or (scale_jump and dx_ratio >= self.max_jump_center_ratio * 0.45)
                ):
                    self.jump_gate_triggers += 1
                    self._joint_window.clear()
                    self._prev_kps = kps
                    self._prev_center = (cx, cy)
                    self._prev_bbox = target.bbox
                    self._prev_track_id = target.track_id
                    self._prev_ts = ts
                    return PoseMetrics(
                        timestamp=ts,
                        posture_regime=regime,
                        torso_angle_deg=round(torso_angle, 1),
                        limb_velocity=0.0,
                        body_excursion=0.0,
                        translation_speed=0.0,
                        isometric_hold=False,
                        kinematic_active=False,
                        jump_gated=True,
                        joint_signals={},
                    )

        # Normalized keypoint signals (in bbox-relative coords for scale invariance)
        signals: dict[str, float] = {}
        if sh_mid is not None:
            signals["shoulder_y"] = (sh_mid[1] - by) / scale
        if hip_mid is not None:
            signals["hip_y"] = (hip_mid[1] - by) / scale
        wrist_mid = _midpoint(kps[KP_L_WRIST], kps[KP_R_WRIST])
        if wrist_mid is not None:
            signals["wrist_y"] = (wrist_mid[1] - by) / scale
            signals["wrist_x"] = (wrist_mid[0] - bx) / scale
        knee_mid = _midpoint(kps[KP_L_KNEE], kps[KP_R_KNEE])
        if knee_mid is not None:
            signals["knee_y"] = (knee_mid[1] - by) / scale
        ankle_mid = _midpoint(kps[KP_L_ANKLE], kps[KP_R_ANKLE])
        if ankle_mid is not None:
            signals["ankle_y"] = (ankle_mid[1] - by) / scale

        # Also track absolute normalized limb positions (essential for jumping jacks / pushups / squats where bbox moves too!)
        limb_indices = (
            KP_L_WRIST, KP_R_WRIST, KP_L_ELBOW, KP_R_ELBOW,
            KP_L_SHOULDER, KP_R_SHOULDER, KP_L_HIP, KP_R_HIP,
            KP_L_KNEE, KP_R_KNEE, KP_L_ANKLE, KP_R_ANKLE,
        )
        for idx in (KP_L_WRIST, KP_R_WRIST, KP_L_KNEE, KP_R_KNEE, KP_L_HIP, KP_R_HIP, KP_L_SHOULDER, KP_R_SHOULDER):
            pt = kps[idx]
            if pt is not None:
                signals[f"k{idx}_y"] = pt[1] / max(1.0, float(frame_height))
                signals[f"k{idx}_x"] = pt[0] / max(1.0, float(frame_width))

        l_elbow = _angle_deg(kps[KP_L_SHOULDER], kps[KP_L_ELBOW], kps[KP_L_WRIST])
        r_elbow = _angle_deg(kps[KP_R_SHOULDER], kps[KP_R_ELBOW], kps[KP_R_WRIST])
        if l_elbow is not None or r_elbow is not None:
            vals = [v for v in (l_elbow, r_elbow) if v is not None]
            signals["elbow_angle"] = (sum(vals) / len(vals)) / 180.0

        l_knee = _angle_deg(kps[KP_L_HIP], kps[KP_L_KNEE], kps[KP_L_ANKLE])
        r_knee = _angle_deg(kps[KP_R_HIP], kps[KP_R_KNEE], kps[KP_R_ANKLE])
        knee_deg: float | None = None
        if l_knee is not None or r_knee is not None:
            vals = [v for v in (l_knee, r_knee) if v is not None]
            knee_deg = sum(vals) / len(vals)
            signals["knee_angle"] = knee_deg / 180.0

        l_hip = _angle_deg(kps[KP_L_SHOULDER], kps[KP_L_HIP], kps[KP_L_KNEE])
        r_hip = _angle_deg(kps[KP_R_SHOULDER], kps[KP_R_HIP], kps[KP_R_KNEE])
        if l_hip is not None or r_hip is not None:
            vals = [v for v in (l_hip, r_hip) if v is not None]
            signals["hip_angle"] = (sum(vals) / len(vals)) / 180.0

        # Frame-to-frame limb velocity normalized by target size & dt
        limb_vel = 0.0
        trans_speed = 0.0
        if self._prev_kps is not None and self._prev_ts is not None:
            dt = ts - self._prev_ts
            if 0.02 <= dt <= 1.2:
                dists: list[float] = []
                for idx in limb_indices:
                    p1, p2 = self._prev_kps[idx], kps[idx]
                    if p1 is not None and p2 is not None:
                        dists.append(math.hypot(p2[0] - p1[0], p2[1] - p1[1]) / scale)
                if dists:
                    # Top-4 fastest moving joints capture limb-specific exercises (curls, raises, bench, mountain climbers)
                    dists.sort(reverse=True)
                    top_k = dists[: max(1, min(4, len(dists)))]
                    limb_vel = (sum(top_k) / len(top_k)) / dt
                if self._prev_center is not None:
                    trans_speed = abs(cx - self._prev_center[0]) / (max(1.0, float(frame_width)) * dt)

        self._prev_kps = kps
        self._prev_center = (cx, cy)
        self._prev_bbox = target.bbox
        self._prev_track_id = target.track_id
        self._prev_ts = ts

        # Rolling 1.8s normalized joint excursion
        self._joint_window.append((ts, signals))
        while self._joint_window and (ts - self._joint_window[0][0]) > 1.8:
            self._joint_window.popleft()

        excursions: list[float] = []
        if len(self._joint_window) >= 3:
            keys_to_check = (
                "k9_y", "k10_y", "k9_x", "k10_x",
                "k13_y", "k14_y", "k13_x", "k14_x",
                "k11_y", "k12_y", "k5_y", "k6_y",
                "elbow_angle", "knee_angle", "hip_angle",
            )
            for k in keys_to_check:
                series = [row[k] for _, row in self._joint_window if k in row]
                if len(series) >= 3:
                    span = max(series) - min(series)
                    # Weight frame-normalized pixel spans relative to target height ratio
                    if k.startswith("k"):
                        norm_span = span * (frame_height / scale)
                    else:
                        norm_span = span
                    excursions.append(norm_span)
        excursions.sort(reverse=True)
        body_excursion = sum(excursions[:3]) / max(1, min(3, len(excursions))) if excursions else 0.0

        # Isometric hold detection strictly for horizontal floor holds (plank / superman).
        # Do NOT treat upright bent knees as wall-sit because sitting on a gym bench resting
        # naturally has knee_deg ~ 90 deg and would prevent set closure!
        isometric_hold = False
        if regime == "horizontal" and len(self._joint_window) >= 4:
            has_arm_support = (kps[KP_L_WRIST] is not None or kps[KP_R_WRIST] is not None or
                               kps[KP_L_ELBOW] is not None or kps[KP_R_ELBOW] is not None)
            if has_arm_support and trans_speed < 0.08:
                isometric_hold = True

        # Walking filter: steady horizontal drift while upright without strong vertical/arm exercise span
        is_walking = (
            regime == "upright"
            and trans_speed >= self.walk_drift_th
            and body_excursion < self.motion_excursion_th * 1.4
        )
        # Require meaningful instantaneous limb speed alongside rolling excursion, tuned to keep
        # controlled slow eccentrics alive while filtering idle chatting/resting.
        dynamic_active = (
            not is_walking
            and (
                limb_vel >= self.motion_velocity_th
                or (body_excursion >= self.motion_excursion_th and limb_vel >= self.motion_velocity_th * 0.62)
            )
        )
        kinematic_active = dynamic_active or isometric_hold

        return PoseMetrics(
            timestamp=ts,
            posture_regime=regime,
            torso_angle_deg=round(torso_angle, 1),
            limb_velocity=round(limb_vel, 3),
            body_excursion=round(body_excursion, 3),
            translation_speed=round(trans_speed, 3),
            isometric_hold=isometric_hold,
            kinematic_active=kinematic_active,
            joint_signals=signals,
        )

    def _reset_kinematics(self) -> None:
        self._prev_kps = None
        self._prev_center = None
        self._prev_bbox = None
        self._prev_track_id = None
        self._prev_ts = None
        self._joint_window.clear()

    def _dominant_posture(self) -> str:
        if not self._active_posture_counts:
            return "standing"
        top = max(self._active_posture_counts.items(), key=lambda kv: kv[1])[0]
        return "prone" if top == "horizontal" else "standing"

    def _record_active_sample(
        self,
        ts: float,
        metrics: PoseMetrics,
        snapshot: TrackingSnapshot,
        rgb: bytes | None,
        frame_width: int,
        frame_height: int,
    ) -> None:
        self._active_posture_counts[metrics.posture_regime] = self._active_posture_counts.get(metrics.posture_regime, 0) + 1
        for k, v in metrics.joint_signals.items():
            if k in ("hip_y", "shoulder_y", "wrist_y", "wrist_x", "knee_y", "ankle_y", "elbow_angle", "knee_angle", "hip_angle"):
                self._active_signals.setdefault(k, []).append((ts, v))

        if rgb and snapshot.target is not None and (ts - self._last_frame_sample_ts) >= self.frame_sample_interval_sec:
            bystanders = [t.bbox for t in snapshot.tracks if t.track_id != snapshot.target.track_id]
            jpg = render_target_context_jpeg(rgb, frame_width, frame_height, snapshot.target.bbox, bystanders)
            self._active_frames.append(SampledFrame(timestamp=ts, rel_sec=round(max(0.0, ts - self._set_start_ts), 2), jpeg_bytes=jpg))
            self._last_frame_sample_ts = ts

    def _run_live_classify(self) -> None:
        if self.classifier is None or self._live_classified or len(self._active_frames) < 3:
            return
        self._live_classified = True
        try:
            self.vlm_calls += 1
            res = self.classifier.classify_clip(
                list(self._active_frames),
                self.catalog,
                posture_hint=self._dominant_posture(),
                priority_ids=self.priority_ids,
                use_scout_gate=self.use_scout_gate,
            )
            self._live_classification = res
        except Exception as exc:
            self.last_rejected_reason = f"live_classify_err:{type(exc).__name__}"

    def _finalize_active_set(self, *, wall_clock_base: float | None = None) -> CompletedSet | None:
        start_ts = self._set_start_ts
        end_ts = max(start_ts, self._last_active_ts)
        work_sec = round(end_ts - start_ts, 2)
        frames = list(self._active_frames)
        signals = dict(self._active_signals)
        posture_hint = self._dominant_posture()
        live_res = self._live_classification

        # Reset active buffers first
        self._active_frames.clear()
        self._active_signals.clear()
        self._active_posture_counts.clear()
        self._live_classification = None
        self._live_classified = False
        self._regime_switch_since = 0.0
        self._dominant_regime = ""

        if work_sec < self.min_set_duration_sec:
            self.last_rejected_reason = f"too_short:{work_sec:.1f}s"
            return None

        # Decide final classification: reuse high-confidence live result for short sets,
        # otherwise run final classification over full-set frames.
        need_final = (
            self.classifier is not None
            and len(frames) >= 2
            and (
                live_res is None
                or not live_res.is_exercising
                or live_res.confidence != "high"
                or (work_sec >= self.live_classify_after_sec + 4.0)
            )
        )

        def _complete_with_result(final_res: VisionClassification | None) -> CompletedSet | None:
            if final_res is None or not final_res.is_exercising or final_res.exercise is None:
                self.last_rejected_reason = final_res.reason if final_res else "no_classifier"
                return None

            ex = final_res.exercise
            joint_series = signals.get(ex.primary_joint) or signals.get("hip_y") or signals.get("wrist_y") or []
            pose_reps, cadence = estimate_reps_from_signal(joint_series)
            reps = final_res.estimated_reps if final_res.estimated_reps is not None else (pose_reps if pose_reps > 0 else None)
            if final_res.mode == "hold":
                reps = None
                cadence = None

            rest_before: float | None = None
            if self._last_completed_end_ts is not None:
                gap = start_ts - self._last_completed_end_ts
                rest_before = round(max(0.0, gap), 2)
            self._last_completed_end_ts = end_ts

            self._set_seq += 1
            base_epoch = wall_clock_base if wall_clock_base is not None else (time.time() - end_ts)
            start_epoch = start_ts if start_ts > 1_000_000_000 else (base_epoch + start_ts)
            end_epoch = end_ts if end_ts > 1_000_000_000 else (base_epoch + end_ts)
            start_dt = datetime.fromtimestamp(start_epoch).astimezone()
            end_dt = datetime.fromtimestamp(end_epoch).astimezone()
            raw_id = f"{ex.id}:{round(start_ts, 1)}:{round(end_ts, 1)}:{self._set_seq}"
            set_id = "fitset_" + hashlib.sha256(raw_id.encode("utf-8")).hexdigest()[:12]

            completed = CompletedSet(
                set_id=set_id,
                exercise_id=ex.id,
                exercise_name_zh=ex.name_zh,
                exercise_name_en=ex.name_en,
                body_part_zh=ex.body_part_zh,
                equipment_zh=ex.equipment_zh,
                mode=final_res.mode,
                started_at=round(start_ts, 2),
                ended_at=round(end_ts, 2),
                work_sec=work_sec,
                rest_before_sec=rest_before,
                reps=reps,
                cadence_spm=cadence,
                confidence=final_res.confidence,
                reason=final_res.reason,
                started_iso=start_dt.isoformat(timespec="seconds"),
                ended_iso=end_dt.isoformat(timespec="seconds"),
                local_start=start_dt.strftime("%H:%M:%S"),
                local_end=end_dt.strftime("%H:%M:%S"),
            )
            self.completed_sets.append(completed)
            if self.on_set_completed is not None:
                self.on_set_completed(completed)
            return completed

        if need_final and self.classifier is not None and self.background_submit is not None:
            prio_copy = list(self.priority_ids)
            clf = self.classifier
            use_scout = self.use_scout_gate

            def _bg_finalize() -> None:
                res = live_res
                try:
                    self.vlm_calls += 1
                    res = clf.classify_clip(
                        frames,
                        self.catalog,
                        posture_hint=posture_hint,
                        priority_ids=prio_copy,
                        use_scout_gate=use_scout,
                    )
                except Exception as exc:
                    self.last_rejected_reason = f"final_classify_err:{type(exc).__name__}"
                _complete_with_result(res)

            self.background_submit(_bg_finalize)
            return None

        final_res = live_res
        if need_final and self.classifier is not None:
            try:
                self.vlm_calls += 1
                final_res = self.classifier.classify_clip(
                    frames,
                    self.catalog,
                    posture_hint=posture_hint,
                    priority_ids=self.priority_ids,
                    use_scout_gate=self.use_scout_gate,
                )
            except Exception as exc:
                self.last_rejected_reason = f"final_classify_err:{type(exc).__name__}"
                if final_res is None:
                    return None

        return _complete_with_result(final_res)

    def step(
        self,
        snapshot: TrackingSnapshot,
        *,
        rgb: bytes | None = None,
        frame_width: int = 640,
        frame_height: int = 480,
        run_live_vlm: bool = True,
        wall_clock_base: float | None = None,
    ) -> CompletedSet | None:
        """Advance the workout state machine by one tracked frame."""
        ts = snapshot.timestamp
        self._last_target_status = snapshot.status
        completed_out: CompletedSet | None = None

        if snapshot.target is None:
            self._reset_kinematics()
            if self._state in ("active_pending", "exercising"):
                if self._inactive_since_ts <= 0.0:
                    self._inactive_since_ts = ts
                if ts - self._inactive_since_ts >= self.rest_confirm_sec:
                    if self._state == "exercising":
                        completed_out = self._finalize_active_set(wall_clock_base=wall_clock_base)
                    else:
                        self._active_frames.clear()
                        self._active_signals.clear()
                    self._state = "resting" if self.completed_sets else "idle"
                    self._inactive_since_ts = 0.0
            return completed_out

        metrics = self._compute_metrics(ts, snapshot.target, frame_width, frame_height)
        self._last_metrics = metrics

        # Maintain rolling activity duty-cycle over the rest confirmation window
        self._recent_active.append((ts, metrics.kinematic_active))
        while self._recent_active and (ts - self._recent_active[0][0]) > self.rest_confirm_sec:
            self._recent_active.popleft()
        window_span = (ts - self._recent_active[0][0]) if len(self._recent_active) >= 2 else 0.0
        window_duty = (
            sum(1 for _, act in self._recent_active if act) / len(self._recent_active)
            if self._recent_active else 0.0
        )
        short_recent = [act for t0, act in self._recent_active if ts - t0 <= 1.6]
        short_duty = (sum(1 for a in short_recent if a) / len(short_recent)) if short_recent else 0.0

        # Trigger rest closure either on sustained low duty-cycle across rest_confirm_sec
        # (immune to single-frame talking/shoulder-rub twitches!) OR full continuous silence.
        should_close_to_rest = (
            self._state == "exercising"
            and window_span >= self.rest_confirm_sec * 0.85
            and window_duty < self.rest_duty_threshold
            and not metrics.kinematic_active
        )

        # Optional L1 heartbeat for very long sets (>40s) to catch sustained animated talking after a set
        if (
            not should_close_to_rest
            and self._state == "exercising"
            and self.background_submit is None
            and self.classifier is not None
            and hasattr(self.classifier, "_scout_is_exercising")
            and (ts - self._set_start_ts) >= self.long_set_heartbeat_sec
            and (ts - self._last_heartbeat_ts) >= 15.0
            and len(self._active_frames) >= 4
        ):
            self._last_heartbeat_ts = ts
            tail_frames = [fr for fr in self._active_frames if ts - fr.timestamp <= 5.0][-3:]
            if len(tail_frames) >= 2:
                try:
                    still_going = self.classifier._scout_is_exercising(tail_frames)
                    if not still_going:
                        # Trim trailing non-exercising tail frames before finalizing
                        cutoff = ts - 4.5
                        while self._active_frames and self._active_frames[-1].timestamp > cutoff:
                            self._active_frames.pop()
                        if self._active_frames:
                            self._last_active_ts = self._active_frames[-1].timestamp
                        should_close_to_rest = True
                except Exception:
                    pass

        if should_close_to_rest:
            completed_out = self._finalize_active_set(wall_clock_base=wall_clock_base)
            self._state = "resting" if self.completed_sets else "idle"
            self._inactive_since_ts = 0.0
            self._recent_active.clear()
            return completed_out

        if metrics.kinematic_active:
            if short_duty >= 0.40 or self._state in ("idle", "resting"):
                self._inactive_since_ts = 0.0
            if self._state in ("idle", "resting"):
                self._state = "active_pending"
                self._set_start_ts = ts
                self._last_active_ts = ts
                self._last_heartbeat_ts = ts
                self._active_frames.clear()
                self._active_signals.clear()
                self._active_posture_counts.clear()
                self._live_classification = None
                self._live_classified = False
                self._dominant_regime = metrics.posture_regime
                self._regime_switch_since = 0.0
                self._record_active_sample(ts, metrics, snapshot, rgb, frame_width, frame_height)
            elif self._state == "active_pending":
                self._last_active_ts = ts
                self._record_active_sample(ts, metrics, snapshot, rgb, frame_width, frame_height)
                if ts - self._set_start_ts >= self.min_active_sec:
                    self._state = "exercising"
            elif self._state == "exercising":
                # Check sharp posture-regime split (e.g., standing <-> horizontal superset with no rest)
                major_regime = "horizontal" if metrics.posture_regime == "horizontal" else "upright"
                dom_major = "horizontal" if self._dominant_regime == "horizontal" else "upright"
                if major_regime != dom_major and (ts - self._set_start_ts) >= self.min_set_duration_sec:
                    if self._regime_switch_since <= 0.0:
                        self._regime_switch_since = ts
                    elif ts - self._regime_switch_since >= 1.8:
                        switch_ts = self._regime_switch_since
                        completed_out = self._finalize_active_set(wall_clock_base=wall_clock_base)
                        self._state = "active_pending"
                        self._set_start_ts = switch_ts
                        self._last_active_ts = ts
                        self._last_heartbeat_ts = ts
                        self._dominant_regime = metrics.posture_regime
                        self._regime_switch_since = 0.0
                        self._record_active_sample(ts, metrics, snapshot, rgb, frame_width, frame_height)
                        return completed_out
                else:
                    self._regime_switch_since = 0.0

                if short_duty >= 0.40:
                    self._last_active_ts = ts
                    self._record_active_sample(ts, metrics, snapshot, rgb, frame_width, frame_height)
                if run_live_vlm and not self._live_classified and (ts - self._set_start_ts) >= self.live_classify_after_sec:
                    self._run_live_classify()
        else:
            if self._state in ("active_pending", "exercising"):
                if self._inactive_since_ts <= 0.0:
                    self._inactive_since_ts = ts
                # Do NOT append resting/cooldown frames into `_active_frames` so VLM sees pure active motion!
                if ts - self._inactive_since_ts >= self.rest_confirm_sec:
                    if self._state == "exercising":
                        completed_out = self._finalize_active_set(wall_clock_base=wall_clock_base)
                    else:
                        self._active_frames.clear()
                        self._active_signals.clear()
                        self._active_posture_counts.clear()
                    self._state = "resting" if self.completed_sets else "idle"
                    self._inactive_since_ts = 0.0
                    self._recent_active.clear()

        return completed_out

    def flush(self, *, wall_clock_base: float | None = None) -> CompletedSet | None:
        """Close any open exercising set at the end of a session or video replay."""
        if self._state == "exercising":
            res = self._finalize_active_set(wall_clock_base=wall_clock_base)
            self._state = "resting" if self.completed_sets else "idle"
            return res
        self._active_frames.clear()
        self._active_signals.clear()
        self._state = "resting" if self.completed_sets else "idle"
        return None

    def status(self, now_ts: float) -> EngineStatus:
        live_ex = (
            self._live_classification.exercise
            if (self._state == "exercising" and self._live_classification and self._live_classification.is_exercising)
            else None
        )
        set_elapsed = max(0.0, now_ts - self._set_start_ts) if self._state in ("active_pending", "exercising") else 0.0
        rest_elapsed = (
            max(0.0, now_ts - self._last_completed_end_ts)
            if (self._state == "resting" and self._last_completed_end_ts is not None)
            else 0.0
        )
        return EngineStatus(
            state=self._state,
            target_status=self._last_target_status,
            current_exercise=live_ex,
            current_set_elapsed_sec=round(set_elapsed, 1),
            rest_elapsed_sec=round(rest_elapsed, 1),
            posture_regime=self._last_metrics.posture_regime if self._last_metrics else "upright",
            kinematic_active=self._last_metrics.kinematic_active if self._last_metrics else False,
            limb_velocity=self._last_metrics.limb_velocity if self._last_metrics else 0.0,
            body_excursion=self._last_metrics.body_excursion if self._last_metrics else 0.0,
            last_completed=self.completed_sets[-1] if self.completed_sets else None,
            last_rejected_reason=self.last_rejected_reason,
            total_sets=len(self.completed_sets),
            vlm_calls=self.vlm_calls,
        )
