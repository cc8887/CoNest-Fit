"""Local atomic workout log, per-exercise aggregation, LAN web dashboard, and CoNest event push.

Stores sessions and completed sets in `/var/lib/conest-cam/fitness_log.json` (0600),
aggregates per-exercise set counts, work duration, and inter-set rest tempo, pushes
compact structured events (`POST /lan/events`) to CoNest core, and serves a lightweight
LAN dashboard on `:8091`.

Zero MaixPy imports; stdlib only. Never logs or exposes Bearer tokens or API keys.
"""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

from exercise_catalog import ExerciseCatalog
from workout_engine import CompletedSet

DEFAULT_DATA_DIR = Path(os.environ.get("CONEST_FIT_DATA_DIR", "/var/lib/conest-cam"))
DEFAULT_LOG_PATH = Path(os.environ.get("CONEST_FIT_LOG_PATH", str(DEFAULT_DATA_DIR / "fitness_log.json")))
DEFAULT_ADMIN_PORT = int(os.environ.get("CONEST_FIT_PORT", "8091"))
DEFAULT_O5_CONFIG = Path("/root/o5_conest_config.json")
DEFAULT_PAIRING_FILE = DEFAULT_DATA_DIR / "o5-pairing.json"
DEFAULT_TOKEN_FILE = DEFAULT_DATA_DIR / "device.token"


def _atomic_write_json(path: Path, payload: dict, mode: int = 0o600) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.name}.{os.getpid()}.tmp")
    raw = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    if os.name == "nt":
        tmp.write_text(raw, encoding="utf-8")
    else:
        fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(raw)
    os.replace(str(tmp), str(p))
    if os.name != "nt":
        try:
            os.chmod(str(p), mode)
        except OSError:
            pass


def resolve_conest_connection(
    *,
    pairing_file: Path = DEFAULT_PAIRING_FILE,
    config_file: Path = DEFAULT_O5_CONFIG,
    token_file: Path = DEFAULT_TOKEN_FILE,
) -> tuple[str, str]:
    """Resolve `(origin, Authorization header)` for CoNest `POST /lan/events`."""
    # 1. Check CoNest O5 0.3.x pairing file first
    try:
        if Path(pairing_file).is_file():
            data = json.loads(Path(pairing_file).read_text(encoding="utf-8"))
            host = str(data.get("host") or "").strip()
            port = int(data.get("port") or 18765)
            token = str(data.get("token") or "").strip()
            scheme = "https" if data.get("tls") else "http"
            if host and token and not data.get("tls"):
                return f"{scheme}://{host}:{port}", f"Bearer {token}"
    except Exception:
        pass

    # 2. Check legacy `/root/o5_conest_config.json`
    origin = ""
    auth = ""
    try:
        if Path(config_file).is_file():
            cfg = json.loads(Path(config_file).read_text(encoding="utf-8"))
            for entry in cfg.get("tools", {}).get("custom", {}).get("mcp", []):
                if isinstance(entry, dict) and entry.get("name") == "conest":
                    endpoint = str(entry.get("endpoint") or "").strip()
                    if endpoint:
                        u = urllib.parse.urlsplit(endpoint)
                        if u.scheme and u.netloc:
                            origin = f"{u.scheme}://{u.netloc}"
                    headers = entry.get("headers") or {}
                    for k, v in headers.items():
                        if str(k).lower() == "authorization":
                            auth = str(v).strip()
                            break
                    break
    except Exception:
        pass

    if not origin:
        env_base = os.environ.get("CONEST_BASE_URL", "").strip()
        if env_base:
            u = urllib.parse.urlsplit(env_base)
            if u.scheme and u.netloc:
                origin = f"{u.scheme}://{u.netloc}"

    if not auth:
        env_tok = os.environ.get("CONEST_DEVICE_TOKEN", "").strip()
        if env_tok:
            auth = env_tok if env_tok.lower().startswith("bearer ") else f"Bearer {env_tok}"

    if not auth and Path(token_file).is_file():
        try:
            tok = Path(token_file).read_text(encoding="utf-8").strip()
            if tok:
                auth = tok if tok.lower().startswith("bearer ") else f"Bearer {tok}"
        except OSError:
            pass

    return origin.rstrip("/"), auth


def to_conest_workout_set_event(
    completed: CompletedSet,
    *,
    exercise_set_number: int,
    exercise_total_work_sec: float,
    session_id: str,
) -> dict:
    """Build standard CoNest `POST /lan/events` DeviceEventEnvelope JSON (no raw video)."""
    rest_part = f"，组间休息 {int(round(completed.rest_before_sec))} 秒" if completed.rest_before_sec is not None else ""
    rep_part = f"，约 {completed.reps} 次" if completed.reps is not None else ""
    summary = (
        f"{completed.exercise_name_zh}（{completed.equipment_zh}）第 {exercise_set_number} 组完成："
        f"{completed.local_start}–{completed.local_end}，持续 {completed.work_sec:.1f} 秒{rep_part}{rest_part}。"
    )
    payload: dict[str, str | int | float | bool] = {
        "sessionId": session_id,
        "exerciseId": completed.exercise_id,
        "exerciseNameZh": completed.exercise_name_zh,
        "exerciseNameEn": completed.exercise_name_en,
        "bodyPartZh": completed.body_part_zh,
        "equipmentZh": completed.equipment_zh,
        "mode": completed.mode,
        "exerciseSetNumber": exercise_set_number,
        "workSec": completed.work_sec,
        "exerciseTotalWorkSec": round(exercise_total_work_sec, 1),
        "localStart": completed.local_start,
        "localEnd": completed.local_end,
        "targetPerson": completed.target_person,
    }
    if completed.rest_before_sec is not None:
        payload["restBeforeSec"] = completed.rest_before_sec
    if completed.reps is not None:
        payload["reps"] = completed.reps
    if completed.cadence_spm is not None:
        payload["cadenceSpm"] = completed.cadence_spm

    return {
        "eventId": completed.set_id,
        "eventType": "workout_set",
        "category": "fitness",
        "title": f"{completed.exercise_name_zh} 第{exercise_set_number}组",
        "summary": summary,
        "occurredAt": completed.started_iso,
        "endedAt": completed.ended_iso,
        "localTime": completed.local_start,
        "confidence": completed.confidence,
        "payload": payload,
        "evidence": [completed.reason] if completed.reason else [],
    }


class CoNestEventPusher:
    """Device-authenticated HTTP client pushing compact workout events to CoNest `POST /lan/events`."""

    def __init__(self, origin: str, auth_header: str, timeout: float = 6.0):
        self.origin = origin.rstrip("/")
        self._auth = auth_header
        self.timeout = timeout
        self.last_ok = False
        self.last_error = ""

    @classmethod
    def auto(cls) -> "CoNestEventPusher":
        origin, auth = resolve_conest_connection()
        return cls(origin, auth)

    @property
    def configured(self) -> bool:
        return bool(self.origin and self._auth)

    def push_event(self, payload: dict) -> bool:
        if not self.configured:
            return False
        req = urllib.request.Request(
            f"{self.origin}/lan/events",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": self._auth,
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                self.last_ok = 200 <= resp.status < 300
                self.last_error = "" if self.last_ok else f"HTTP {resp.status}"
                return self.last_ok
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            self.last_ok = False
            self.last_error = type(exc).__name__
            return False


class WorkoutLogStore:
    """Thread-safe atomic workout session & per-exercise set/time store."""

    def __init__(self, path: Path = DEFAULT_LOG_PATH):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._data = self._load()
        if not self._data.get("activeSessionId"):
            self._start_new_session_unlocked()

    def _load(self) -> dict:
        if self.path.is_file():
            try:
                parsed = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(parsed, dict) and isinstance(parsed.get("sessions"), list):
                    return parsed
            except Exception:
                pass
        return {"version": 1, "activeSessionId": "", "activeProgramId": "", "sessions": []}

    def _save_unlocked(self) -> None:
        _atomic_write_json(self.path, self._data, mode=0o600)

    def _start_new_session_unlocked(self) -> dict:
        now = datetime.now().astimezone()
        sid = now.strftime("fit_%Y%m%d_%H%M%S")
        session = {
            "sessionId": sid,
            "date": now.strftime("%Y-%m-%d"),
            "startedAt": now.isoformat(timespec="seconds"),
            "sets": [],
        }
        self._data["sessions"].append(session)
        # Keep most recent 40 sessions on device
        self._data["sessions"] = self._data["sessions"][-40:]
        self._data["activeSessionId"] = sid
        self._save_unlocked()
        return session

    def _current_session_unlocked(self) -> dict:
        sid = self._data.get("activeSessionId")
        for s in reversed(self._data["sessions"]):
            if s.get("sessionId") == sid:
                return s
        return self._start_new_session_unlocked()

    def start_new_session(self) -> str:
        with self._lock:
            s = self._start_new_session_unlocked()
            return str(s["sessionId"])

    def set_active_program(self, program_id: str) -> None:
        with self._lock:
            self._data["activeProgramId"] = str(program_id or "").strip()
            self._save_unlocked()

    def active_program_id(self) -> str:
        with self._lock:
            return str(self._data.get("activeProgramId") or "")

    def record_set(self, completed: CompletedSet) -> dict:
        with self._lock:
            session = self._current_session_unlocked()
            # Idempotent by set_id
            for existing in session["sets"]:
                if existing.get("set_id") == completed.set_id:
                    return dict(existing)

            same_ex_prior = sum(1 for row in session["sets"] if row.get("exercise_id") == completed.exercise_id)
            ex_set_num = same_ex_prior + 1
            row = asdict(completed)
            row["exercise_set_number"] = ex_set_num
            row["global_set_number"] = len(session["sets"]) + 1
            session["sets"].append(row)
            self._save_unlocked()
            return dict(row)

    def delete_last_set(self) -> bool:
        with self._lock:
            session = self._current_session_unlocked()
            if not session["sets"]:
                return False
            session["sets"].pop()
            self._save_unlocked()
            return True

    def current_summary(self) -> dict:
        with self._lock:
            session = self._current_session_unlocked()
            sets = list(session.get("sets") or [])
            by_ex: dict[str, dict] = {}
            order: list[str] = []
            total_work = 0.0
            total_rest = 0.0
            rest_count = 0

            for s in sets:
                eid = str(s["exercise_id"])
                work = float(s.get("work_sec") or 0.0)
                rest = s.get("rest_before_sec")
                total_work += work
                if rest is not None:
                    total_rest += float(rest)
                    rest_count += 1
                if eid not in by_ex:
                    order.append(eid)
                    by_ex[eid] = {
                        "exerciseId": eid,
                        "nameZh": s["exercise_name_zh"],
                        "nameEn": s["exercise_name_en"],
                        "bodyPartZh": s.get("body_part_zh") or "",
                        "equipmentZh": s.get("equipment_zh") or "",
                        "mode": s.get("mode") or "rep",
                        "setsCount": 0,
                        "totalWorkSec": 0.0,
                        "totalReps": 0,
                        "restSamples": [],
                        "sets": [],
                    }
                agg = by_ex[eid]
                agg["setsCount"] += 1
                agg["totalWorkSec"] = round(agg["totalWorkSec"] + work, 1)
                if isinstance(s.get("reps"), int):
                    agg["totalReps"] += s["reps"]
                if rest is not None:
                    agg["restSamples"].append(float(rest))
                agg["sets"].append({
                    "setNumber": s.get("exercise_set_number", agg["setsCount"]),
                    "globalSetNumber": s.get("global_set_number", 0),
                    "localStart": s.get("local_start") or "",
                    "localEnd": s.get("local_end") or "",
                    "workSec": work,
                    "restBeforeSec": rest,
                    "reps": s.get("reps"),
                    "cadenceSpm": s.get("cadence_spm"),
                    "confidence": s.get("confidence") or "medium",
                })

            exercises_out = []
            for eid in order:
                agg = by_ex[eid]
                rs = agg.pop("restSamples")
                agg["avgWorkSec"] = round(agg["totalWorkSec"] / max(1, agg["setsCount"]), 1)
                agg["avgRestSec"] = round(sum(rs) / len(rs), 1) if rs else None
                exercises_out.append(agg)

            return {
                "sessionId": session["sessionId"],
                "date": session["date"],
                "startedAt": session["startedAt"],
                "activeProgramId": self._data.get("activeProgramId") or "",
                "totalSets": len(sets),
                "totalWorkSec": round(total_work, 1),
                "avgRestSec": round(total_rest / rest_count, 1) if rest_count else None,
                "exercises": exercises_out,
                "sets": sets,
            }


_DASHBOARD_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>CoNest Fit · 健身节奏监控</title>
<style>
  body { font-family: system-ui, -apple-system, sans-serif; background:#0d141a; color:#e6f0f2; margin:0; padding:16px; }
  .wrap { max-width:900px; margin:0 auto; }
  .hdr { display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; border-bottom:1px solid #1e2d38; padding-bottom:12px; }
  .pill { padding:4px 10px; border-radius:999px; font-size:13px; background:#14362b; color:#4ade80; }
  .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(160px,1fr)); gap:10px; margin:14px 0; }
  .card { background:#131f28; border:1px solid #1f313e; border-radius:10px; padding:12px; }
  .k { font-size:12px; color:#8ba3b3; }
  .v { font-size:22px; font-weight:700; margin-top:4px; color:#f4fbfc; }
  table { width:100%; border-collapse:collapse; margin-top:10px; font-size:14px; }
  th, td { text-align:left; padding:8px; border-bottom:1px solid #1e2d38; }
  th { color:#8ba3b3; font-weight:600; }
  button, select { background:#1a2b37; color:#e6f0f2; border:1px solid #2b4556; border-radius:8px; padding:6px 10px; cursor:pointer; }
  button:hover { background:#233a49; }
</style>
</head>
<body>
<div class="wrap">
  <div class="hdr">
    <div><h2 style="margin:0">CoNest Fit · 健身记录与节奏</h2><div id="sub" class="k">加载中...</div></div>
    <div style="display:flex;gap:8px;align-items:center">
      <select id="prog"></select>
      <button onclick="newSession()">开始新场次</button>
    </div>
  </div>
  <div class="grid">
    <div class="card"><div class="k">当前状态</div><div id="st" class="v">--</div></div>
    <div class="card"><div class="k">目标人锁定</div><div id="lock" class="v">--</div></div>
    <div class="card"><div class="k">本场总组数</div><div id="sets" class="v">0</div></div>
    <div class="card"><div class="k">平均组间休息</div><div id="rest" class="v">--</div></div>
  </div>
  <div class="card">
    <div style="font-weight:700;margin-bottom:6px">按动作汇总（收敛至 one-more-rep 动作库）</div>
    <table><thead><tr><th>动作</th><th>器械/部位</th><th>组数</th><th>总练习时间</th><th>平均休息</th><th>各组明细</th></tr></thead>
    <tbody id="exbody"></tbody></table>
  </div>
</div>
<script>
async function refresh() {
  const r = await fetch('/api/state');
  const d = await r.json();
  document.getElementById('sub').textContent = `场次 ${d.summary.sessionId} · 今日 ${d.summary.date}`;
  document.getElementById('st').textContent = d.live.stateLabel || d.live.state;
  document.getElementById('lock').textContent = d.live.targetStatus;
  document.getElementById('sets').textContent = d.summary.totalSets;
  document.getElementById('rest').textContent = d.summary.avgRestSec != null ? d.summary.avgRestSec + 's' : '--';
  const sel = document.getElementById('prog');
  if (!sel.options.length) {
    sel.innerHTML = '<option value="">全部动作库（默认）</option>' +
      d.programs.map(p => `<option value="${p.id}">${p.name}</option>`).join('');
    sel.onchange = async () => {
      await fetch('/api/program', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({programId: sel.value})});
      refresh();
    };
  }
  sel.value = d.summary.activeProgramId || '';
  const tb = document.getElementById('exbody');
  if (!d.summary.exercises.length) {
    tb.innerHTML = '<tr><td colspan="6" style="color:#8ba3b3">尚无已完成组记录</td></tr>';
  } else {
    tb.innerHTML = d.summary.exercises.map(ex => {
      const det = ex.sets.map(s => `#${s.setNumber} ${s.localStart}-${s.localEnd} (${s.workSec}s${s.restBeforeSec!=null?', 休'+Math.round(s.restBeforeSec)+'s':''})`).join('<br>');
      return `<tr><td><b>${ex.nameZh}</b><div class="k">${ex.exerciseId} · ${ex.nameEn}</div></td>
        <td>${ex.equipmentZh} / ${ex.bodyPartZh}</td><td><b>${ex.setsCount} 组</b></td>
        <td>${ex.totalWorkSec}s</td><td>${ex.avgRestSec!=null?ex.avgRestSec+'s':'--'}</td><td>${det}</td></tr>`;
    }).join('');
  }
}
async function newSession() {
  await fetch('/api/session/new', {method:'POST'});
  refresh();
}
refresh();
setInterval(refresh, 2000);
</script>
</body>
</html>
"""


class FitnessDashboardServer:
    """Lightweight LAN HTTP server on MaixCAM2 (`:8091`) exposing live state & rhythm log."""

    def __init__(
        self,
        store: WorkoutLogStore,
        catalog: ExerciseCatalog,
        live_provider,
        *,
        host: str = "0.0.0.0",
        port: int = DEFAULT_ADMIN_PORT,
        on_program_change=None,
    ):
        self.store = store
        self.catalog = catalog
        self.live_provider = live_provider
        self.host = host
        self.port = port
        self.on_program_change = on_program_change
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def _send(self, code: int, body: bytes, ctype: str):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path == "/" or self.path.startswith("/?"):
                    self._send(200, _DASHBOARD_HTML.encode("utf-8"), "text/html; charset=utf-8")
                    return
                if self.path == "/api/state":
                    payload = {
                        "summary": parent.store.current_summary(),
                        "live": parent.live_provider(),
                        "programs": [{"id": p["id"], "name": p["name"]} for p in parent.catalog.programs],
                    }
                    self._send(200, json.dumps(payload, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")
                    return
                self._send(404, b'{"error":"not_found"}', "application/json")

            def do_POST(self):
                length = min(8192, int(self.headers.get("Content-Length") or 0))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                if self.path == "/api/session/new":
                    sid = parent.store.start_new_session()
                    self._send(200, json.dumps({"sessionId": sid}).encode("utf-8"), "application/json")
                    return
                if self.path == "/api/program":
                    try:
                        body = json.loads(raw.decode("utf-8"))
                    except Exception:
                        body = {}
                    pid = str(body.get("programId") or "")
                    parent.store.set_active_program(pid)
                    if parent.on_program_change:
                        parent.on_program_change(pid)
                    self._send(200, json.dumps({"programId": pid}).encode("utf-8"), "application/json")
                    return
                self._send(404, b'{"error":"not_found"}', "application/json")

        self._server = ThreadingHTTPServer((self.host, self.port), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._server is not None:
            try:
                self._server.shutdown()
                self._server.server_close()
            except Exception:
                pass
            self._server = None
