"""Exercise catalog and deterministic convergence backed by one-more-rep (MIT dataset text).

Loads `catalog_data.json` (curated gym & bodyweight core items + full 1,324-item
one-more-rep index + workout split templates), formats a compact prompt table for
OpenBMB vision models, and deterministically converges any model prediction to a
canonical exercise item in the library.

Zero MaixPy imports; stdlib only.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re

DEFAULT_CATALOG_PATH = Path(__file__).resolve().with_name("catalog_data.json")

_SPLIT_RE = re.compile(r"[\s/\-_(),（）、·+]+")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")

EQUIPMENT_ALIASES = {
    "bodyweight": "body weight",
    "body weight": "body weight",
    "自重": "body weight",
    "徒手": "body weight",
    "barbell": "barbell",
    "杠铃": "barbell",
    "dumbbell": "dumbbell",
    "哑铃": "dumbbell",
    "cable": "cable",
    "绳索": "cable",
    "龙门架": "cable",
    "machine": "leverage machine",
    "leverage machine": "leverage machine",
    "固定器械": "leverage machine",
    "器械": "leverage machine",
    "smith": "smith machine",
    "smith machine": "smith machine",
    "史密斯": "smith machine",
    "史密斯机": "smith machine",
    "kettlebell": "kettlebell",
    "壶铃": "kettlebell",
    "band": "band",
    "弹力带": "band",
}


@dataclass(frozen=True)
class ExerciseItem:
    id: str
    name_zh: str
    name_en: str
    body_part: str
    body_part_zh: str
    equipment: str
    equipment_zh: str
    target_zh: str
    mode: str = "rep"           # "rep" | "hold"
    posture: str = "standing"   # standing | prone | supine | seated | hanging | kneeling
    primary_joint: str = "hip_y"
    aliases: tuple[str, ...] = ()
    is_core: bool = False

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "nameZh": self.name_zh,
            "nameEn": self.name_en,
            "bodyPart": self.body_part,
            "bodyPartZh": self.body_part_zh,
            "equipment": self.equipment,
            "equipmentZh": self.equipment_zh,
            "targetZh": self.target_zh,
            "mode": self.mode,
            "posture": self.posture,
            "primaryJoint": self.primary_joint,
        }


def _normalize_text(raw: str) -> str:
    return re.sub(r"\s+", " ", (raw or "").strip().lower())


def _tokenize(raw: str) -> set[str]:
    norm = _normalize_text(raw)
    if not norm:
        return set()
    tokens: set[str] = set()
    for part in _SPLIT_RE.split(norm):
        if not part:
            continue
        tokens.add(part)
        if _CJK_RE.search(part):
            cjk_chars = "".join(_CJK_RE.findall(part))
            if len(cjk_chars) >= 2:
                for i in range(len(cjk_chars) - 1):
                    tokens.add(cjk_chars[i : i + 2])
                tokens.add(cjk_chars)
            elif cjk_chars:
                tokens.add(cjk_chars)
    return tokens


def _canonical_equipment(raw: str) -> str:
    norm = _normalize_text(raw)
    if not norm:
        return ""
    if norm in EQUIPMENT_ALIASES:
        return EQUIPMENT_ALIASES[norm]
    for k, v in EQUIPMENT_ALIASES.items():
        if k in norm:
            return v
    return norm


def _infer_mode_and_posture(item: dict) -> tuple[str, str, str]:
    name_l = (item.get("name") or "").lower()
    zh = item.get("nameZh") or ""
    if "plank" in name_l or "平板支撑" in zh or "wall sit" in name_l or "hold" in name_l:
        return "hold", "prone" if "plank" in name_l or "平板" in zh else "standing", "hold_torso"
    if "push-up" in name_l or "push up" in name_l or "俯卧撑" in zh or "mountain climber" in name_l or "登山者" in zh:
        return "rep", "prone", "shoulder_y" if "push" in name_l or "俯卧撑" in zh else "knee_y"
    if "bench press" in name_l or "lying" in name_l or "crunch" in name_l or "sit-up" in name_l or "glute bridge" in name_l:
        return "rep", "supine", "wrist_y" if "press" in name_l else "shoulder_y"
    if "seated" in name_l or "pulldown" in name_l or "leg press" in name_l or "leg extension" in name_l:
        return "rep", "seated", "wrist_y"
    if "pull-up" in name_l or "chin-up" in name_l or "hanging" in name_l or "dip" in name_l:
        return "rep", "hanging", "shoulder_y"
    if "curl" in name_l or "pushdown" in name_l or "弯举" in zh:
        return "rep", "standing", "elbow_angle"
    if "squat" in name_l or "lunge" in name_l or "deadlift" in name_l or "深蹲" in zh or "硬拉" in zh:
        return "rep", "standing", "hip_y"
    return "rep", "standing", "wrist_y"


class ExerciseCatalog:
    """Loads one-more-rep derived catalog and converges VLM predictions to canonical items."""

    def __init__(self, data: dict):
        self.source = str(data.get("source") or "one-more-rep")
        self.programs: list[dict] = list(data.get("programs") or [])
        self.core: list[ExerciseItem] = []
        self.by_id: dict[str, ExerciseItem] = {}
        self._alias_exact: dict[str, str] = {}
        self._tokens_by_id: dict[str, set[str]] = {}

        for row in data.get("core") or []:
            item = ExerciseItem(
                id=str(row["id"]),
                name_zh=str(row["nameZh"]),
                name_en=str(row["name"]),
                body_part=str(row.get("bodyPart") or ""),
                body_part_zh=str(row.get("bodyPartZh") or ""),
                equipment=str(row.get("equipment") or ""),
                equipment_zh=str(row.get("equipmentZh") or ""),
                target_zh=str(row.get("targetZh") or ""),
                mode=str(row.get("mode") or "rep"),
                posture=str(row.get("posture") or "standing"),
                primary_joint=str(row.get("primaryJoint") or "hip_y"),
                aliases=tuple(str(a) for a in (row.get("aliases") or []) if str(a).strip()),
                is_core=True,
            )
            self.core.append(item)
            self._register(item)

        for row in data.get("index") or []:
            eid = str(row["id"])
            if eid in self.by_id:
                continue
            mode, posture, joint = _infer_mode_and_posture(row)
            item = ExerciseItem(
                id=eid,
                name_zh=str(row["nameZh"]),
                name_en=str(row["name"]),
                body_part=str(row.get("bodyPart") or ""),
                body_part_zh=str(row.get("bodyPartZh") or ""),
                equipment=str(row.get("equipment") or ""),
                equipment_zh=str(row.get("equipmentZh") or ""),
                target_zh=str(row.get("targetZh") or ""),
                mode=mode,
                posture=posture,
                primary_joint=joint,
                aliases=tuple(str(a) for a in (row.get("aliases") or []) if str(a).strip()),
                is_core=False,
            )
            self._register(item)

    def _register(self, item: ExerciseItem) -> None:
        self.by_id[item.id] = item
        names = [item.name_zh, item.name_en, *item.aliases]
        toks: set[str] = set()
        for n in names:
            norm = _normalize_text(n)
            if norm and (norm not in self._alias_exact or item.is_core):
                self._alias_exact[norm] = item.id
            toks |= _tokenize(n)
        self._tokens_by_id[item.id] = toks

    @classmethod
    def load(cls, path: Path = DEFAULT_CATALOG_PATH) -> "ExerciseCatalog":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(raw)

    def get(self, exercise_id: str) -> ExerciseItem | None:
        return self.by_id.get(str(exercise_id).strip())

    def program_exercise_ids(self, program_id: str) -> list[str]:
        for prog in self.programs:
            if prog.get("id") == program_id:
                seen: list[str] = []
                for day in prog.get("days") or []:
                    for eid in day.get("exerciseIds") or []:
                        if eid in self.by_id and eid not in seen:
                            seen.append(eid)
                return seen
        return []

    def format_prompt_catalog(
        self,
        *,
        priority_ids: list[str] | None = None,
        posture_hint: str = "",
    ) -> str:
        """Format compact one-more-rep catalog table for OpenBMB VLM convergence."""
        lines: list[str] = []
        prio_set = set(priority_ids or [])
        if prio_set:
            prio_items = [self.by_id[eid] for eid in (priority_ids or []) if eid in self.by_id]
            if prio_items:
                lines.append("【当前优先训练计划候选】")
                for it in prio_items:
                    lines.append(f"{it.id}|{it.name_zh}({it.name_en})[{it.equipment_zh}/{it.mode}]")

        groups: dict[str, list[ExerciseItem]] = {}
        for it in self.core:
            if it.id in prio_set:
                continue
            groups.setdefault(it.body_part_zh or "其他", []).append(it)

        order = ["胸部", "背部", "大腿", "肩部", "上臂", "腰腹", "有氧", "小腿"]
        ordered_keys = [k for k in order if k in groups] + [k for k in groups if k not in order]
        for group in ordered_keys:
            parts: list[str] = []
            for it in groups[group]:
                # Include up to 3 concise Chinese equivalent gym aliases directly in prompt
                zh_aliases = [
                    a for a in it.aliases
                    if _CJK_RE.search(a) and a != it.name_zh and len(a) <= 10
                ][:3]
                alias_txt = f"({'/'.join(zh_aliases)})" if zh_aliases else ""
                parts.append(f"{it.id}:{it.name_zh}{alias_txt}[{it.name_en}]")
            lines.append(f"[{group}] " + "; ".join(parts))

        if posture_hint:
            lines.append(f"（端侧姿态参考：目标人当前躯干姿态接近 {posture_hint}，仅作参考，请以画面实见为准）")
        return "\n".join(lines)

    def converge(
        self,
        *,
        exercise_id: str = "",
        suggested_name_zh: str = "",
        suggested_name_en: str = "",
        equipment: str = "",
        body_part: str = "",
        posture_hint: str = "",
    ) -> ExerciseItem | None:
        """Deterministically map model output to a canonical one-more-rep ExerciseItem."""
        clean_id = str(exercise_id or "").strip()
        if clean_id in self.by_id:
            return self.by_id[clean_id]
        # Accept numeric IDs missing leading zeros (e.g., "43" -> "0043")
        if clean_id.isdigit():
            padded = clean_id.zfill(4)
            if padded in self.by_id:
                return self.by_id[padded]

        # Exact alias / name lookup (core prioritized during registration)
        for cand in (suggested_name_zh, suggested_name_en):
            norm = _normalize_text(cand)
            if norm and norm in self._alias_exact:
                return self.by_id[self._alias_exact[norm]]

        # Token & equipment weighted fuzzy search over all 1,324 one-more-rep items
        query_tokens = _tokenize(suggested_name_zh) | _tokenize(suggested_name_en)
        if not query_tokens:
            return None
        eq_norm = _canonical_equipment(equipment)
        bp_norm = _normalize_text(body_part)

        best_item: ExerciseItem | None = None
        best_score = 0.0
        for item in self.by_id.values():
            it_tokens = self._tokens_by_id[item.id]
            overlap = query_tokens & it_tokens
            if not overlap:
                continue
            union_size = max(1, len(query_tokens | it_tokens))
            # Recall-heavy F1 so short names like "俯卧撑" match "跪姿俯卧撑（男）" cleanly
            recall = len(overlap) / max(1, len(query_tokens))
            jaccard = len(overlap) / union_size
            score = recall * 0.65 + jaccard * 0.35

            if eq_norm and item.equipment == eq_norm:
                score += 0.22
            elif eq_norm and item.equipment and item.equipment != eq_norm:
                score -= 0.08
            if bp_norm and (bp_norm in item.body_part.lower() or bp_norm in item.body_part_zh):
                score += 0.10
            if posture_hint and item.posture == posture_hint:
                score += 0.06
            if item.is_core:
                score += 0.14

            if score > best_score:
                best_score = score
                best_item = item

        return best_item if best_score >= 0.28 else None
