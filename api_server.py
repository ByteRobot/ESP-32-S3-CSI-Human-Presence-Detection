import asyncio
import json
import math
import os
import re
import socket
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from fastapi import Body, FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from csi_intelligence import (
    AdaptivePresenceEngine,
    IntelligenceConfig,
    extract_spectral_motion_features,
    sanitize_iq_frame,
)

MODEL_PATH = Path(r"D:\esp_csi_lab\model_rf_window.joblib")
PROFILES_PATH = Path(r"D:\esp_csi_lab\room_profiles.json")
ADAPTERS_DIR = Path(r"D:\esp_csi_lab\room_adapters")
ADAPTERS_DIR.mkdir(parents=True, exist_ok=True)

UDP_HOST = "0.0.0.0"
UDP_PORT = 5555
INFER_INTERVAL_SEC = 0.20
PRINT_INTERVAL_SEC = 0.25
ESP_OFFLINE_SEC = 2.5

MAX_HISTORY = 100

SENSITIVITY_PRESETS: dict[str, dict[str, float]] = {
    "low": {"rssi_tol": 3.0, "amp_tol": 3.8, "empty_boost": 0.66, "enter_occ": 0.64, "exit_occ": 0.34, "dwell": 1.8},
    "medium": {"rssi_tol": 1.8, "amp_tol": 2.2, "empty_boost": 0.60, "enter_occ": 0.58, "exit_occ": 0.36, "dwell": 1.4},
    "high": {"rssi_tol": 1.1, "amp_tol": 1.3, "empty_boost": 0.58, "enter_occ": 0.54, "exit_occ": 0.38, "dwell": 1.1},
}

passby_cfg: dict[str, Any] = {
    "enabled": True,
    "threshold": 2.35,      # ~1.5m near-field tuneable z-score
    "cooldown_sec": 3.0,    # repeated triggers rokne ke liye
    "hold_sec": 2.8,        # GUI alert kitni der active rahe
}


class CalibrateStartReq(BaseModel):
    room_name: str = Field(min_length=1, max_length=60)
    seconds: int = Field(default=15, ge=5, le=120)
    sensitivity: str | None = None


class ProfileSelectReq(BaseModel):
    room_name: str | None = None
    sensitivity: str | None = None


class AdaptRecordReq(BaseModel):
    room_name: str = Field(min_length=1, max_length=60)
    kind: str = Field(pattern="^(empty|motion)$")
    seconds: int = Field(default=15, ge=5, le=90)


class AdaptBuildReq(BaseModel):
    room_name: str = Field(min_length=1, max_length=60)
    sensitivity: str | None = None


class PassByDetector:
    """Separate fast pass-by detector (~1.5m near-field burst) without touching RF/adapter state."""

    def __init__(self, baseline_len: int = 40) -> None:
        self.baseline: deque[float] = deque(maxlen=baseline_len)
        self.prev_amp_mean: float | None = None
        self.prev_phase_rms: float | None = None
        self.last_trigger_ts = 0.0
        self.alert_until_ts = 0.0
        self.count = 0

    def update(self, rssi: float, amps: np.ndarray, phases: np.ndarray, now_mono: float) -> dict[str, Any]:
        amp_mean = float(np.mean(amps))
        phase_rms = float(np.sqrt(np.mean(np.square(phases)))) if len(phases) else 0.0

        if self.prev_amp_mean is None or self.prev_phase_rms is None:
            self.prev_amp_mean = amp_mean
            self.prev_phase_rms = phase_rms
            self.baseline.append(0.0)
            return {"triggered": False, "active": False, "score": 0.0, "count": self.count}

        d_amp = abs(amp_mean - self.prev_amp_mean) / (abs(self.prev_amp_mean) + 1e-6)
        d_phase = abs(phase_rms - self.prev_phase_rms)
        burst = (d_amp * 18.0) + (d_phase * 2.2)

        self.prev_amp_mean = amp_mean
        self.prev_phase_rms = phase_rms

        base_arr = np.asarray(self.baseline, dtype=np.float64)
        mu = float(np.mean(base_arr)) if len(base_arr) else 0.0
        sd = float(np.std(base_arr)) if len(base_arr) > 3 else 0.25
        thresh = float(passby_cfg["threshold"])
        z_score = (burst - mu) / max(sd, 0.15)

        if z_score < thresh:
            self.baseline.append(burst)

        triggered = False
        if (
            bool(passby_cfg["enabled"])
            and z_score >= thresh
            and (now_mono - self.last_trigger_ts) >= float(passby_cfg["cooldown_sec"])
        ):
            triggered = True
            self.last_trigger_ts = now_mono
            self.alert_until_ts = now_mono + float(passby_cfg["hold_sec"])
            self.count += 1

        active = bool(passby_cfg["enabled"]) and (now_mono <= self.alert_until_ts)
        score = round(float(np.clip((z_score / max(thresh, 0.1)) * 65.0, 0.0, 100.0)), 1)
        return {"triggered": triggered, "active": active, "score": score, "count": self.count}

    def clear(self) -> None:
        self.alert_until_ts = 0.0


def safe_slug(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip()).strip("_").lower()
    return slug or "default_room"


def adapter_file_for(room_name: str) -> Path:
    return ADAPTERS_DIR / f"{safe_slug(room_name)}.joblib"


def load_profiles() -> dict[str, Any]:
    if PROFILES_PATH.exists():
        try:
            data = json.loads(PROFILES_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data.setdefault("active_room", None)
                data.setdefault("sensitivity", "medium")
                data.setdefault("rooms", {})
                return data
        except Exception:
            pass
    return {"active_room": None, "sensitivity": "medium", "rooms": {}}


def save_profiles_atomic(data: dict[str, Any]) -> None:
    tmp_path = PROFILES_PATH.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp_path, PROFILES_PATH)


def _load_model_bundle(path: Path) -> tuple[Any, list[str], int, list[str], int]:
    bundle = joblib.load(path)
    if isinstance(bundle, dict):
        model = bundle.get("model") or bundle.get("estimator") or bundle.get("clf")
        cols = list(
            bundle.get("active_cols")
            or bundle.get("feature_cols")
            or bundle.get("features")
            or bundle.get("feature_names")
            or getattr(model, "feature_names_in_", [])
            or []
        )
        w_size = int(bundle.get("win_size") or bundle.get("window_size") or 10)
    else:
        model = bundle
        cols = list(getattr(model, "feature_names_in_", []) or [])
        w_size = 10

    if model is None or not hasattr(model, "predict_proba"):
        raise RuntimeError("Loaded model does not support predict_proba()")

    model_classes = list(model.classes_)
    empty_index = model_classes.index("baseline") if "baseline" in model_classes else 0
    return model, cols, max(1, w_size), model_classes, empty_index


clf, feature_cols, win_size, classes, empty_idx = _load_model_bundle(MODEL_PATH)
EXPECTED_FEATURES = int(getattr(clf, "n_features_in_", 0) or 0)

state_lock = threading.Lock()
clf_lock = threading.Lock()
profiles_data = load_profiles()
loaded_adapters: dict[str, dict[str, Any]] = {}
passby_detector = PassByDetector()

stop_event = threading.Event()
udp_thread: threading.Thread | None = None
broadcaster_task: asyncio.Task | None = None
event_loop: asyncio.AbstractEventLoop | None = None
pending_broadcast: dict[str, Any] | None = None
broadcast_event: asyncio.Event | None = None


def get_room_adapter(room_name: str | None) -> dict[str, Any] | None:
    if not room_name:
        return None
    with state_lock:
        cached = loaded_adapters.get(room_name)
    if cached is not None:
        return cached
    path = adapter_file_for(room_name)
    if not path.exists():
        return None
    try:
        obj = joblib.load(path)
        if isinstance(obj, dict) and "scaler" in obj and "model" in obj:
            with state_lock:
                loaded_adapters[room_name] = obj
            return obj
    except Exception:
        return None
    return None


latest_status: dict[str, Any] = {
    "state": "ESP OFFLINE",
    "esp_online": False,
    "confidence": 0.0,
    "empty_prob": 0.0,
    "raw_label": "none",
    "raw_confidence": 0.0,
    "packets_received": 0,
    "parse_errors": 0,
    "last_error": None,
    "active_room": profiles_data.get("active_room"),
    "calibrated_room": None,
    "active_mode": "raw",
    "sensitivity": profiles_data.get("sensitivity", "medium"),
    "calibration_active": False,
    "passby_enabled": True,
    "passby_alert": False,
    "passby_zone": "CLEAR",
    "passby_score": 0.0,
    "passby_count": 0,
    "passby_threshold": passby_cfg["threshold"],
    "passby_last_at": None,
    "updated_at": None,
}

history_log: deque[dict[str, Any]] = deque(maxlen=MAX_HISTORY)
ws_clients: set[WebSocket] = set()

calib_state: dict[str, Any] = {
    "active": False,
    "room_name": None,
    "ends_at": 0.0,
    "samples": [],
    "last_error": None,
}

adapt_state: dict[str, Any] = {
    "active": False,
    "room_name": None,
    "kind": None,
    "ends_at": 0.0,
    "buffers": {},
    "last_result": None,
}


def parse_csi_line(line: str) -> tuple[float, np.ndarray, np.ndarray] | None:
    if "CSI_DATA" not in line:
        return None
    lb = line.find("[")
    rb = line.rfind("]")
    if lb == -1 or rb == -1 or rb <= lb:
        return None

    prefix_parts = [p.strip() for p in line[:lb].split(",") if p.strip() != ""]
    rssi = 0.0
    for token in reversed(prefix_parts):
        try:
            val = float(token)
            if -120.0 <= val <= 10.0:
                rssi = val
                break
        except ValueError:
            continue

    nums = [int(x) for x in line[lb + 1 : rb].replace(",", " ").split() if x.lstrip("-").isdigit()]
    if len(nums) < 10:
        return None

    amps, phases = sanitize_iq_frame(nums)
    return rssi, amps, phases


def _frame_to_active_amps(amps: np.ndarray) -> np.ndarray:
    if not feature_cols:
        return amps.astype(np.float64)
    vals = np.zeros(len(feature_cols), dtype=np.float64)
    n_amps = len(amps)
    for i, col in enumerate(feature_cols):
        if col.startswith("amp_"):
            try:
                idx = int(col.split("_", 1)[1])
                if 0 <= idx < n_amps:
                    vals[i] = float(amps[idx])
            except ValueError:
                pass
    return vals


def build_feature_vector(rssi_win: deque[float], amp_win: deque[np.ndarray]) -> np.ndarray:
    frames = [_frame_to_active_amps(a) for a in amp_win]
    if not frames:
        return np.zeros(EXPECTED_FEATURES or len(feature_cols), dtype=np.float64)

    flat = np.concatenate(frames, axis=0).astype(np.float64)

    if EXPECTED_FEATURES > 0 and flat.size < EXPECTED_FEATURES:
        rssi_arr = np.asarray(rssi_win, dtype=np.float64)
        amp_mat = np.vstack(frames)
        extra = np.array(
            [
                float(np.mean(rssi_arr)),
                float(np.std(rssi_arr)),
                float(np.mean(amp_mat)),
                float(np.std(amp_mat)),
            ],
            dtype=np.float64,
        )
        flat = np.concatenate([flat, extra], axis=0)

    if EXPECTED_FEATURES > 0:
        if flat.size < EXPECTED_FEATURES:
            flat = np.pad(flat, (0, EXPECTED_FEATURES - flat.size), mode="constant")
        elif flat.size > EXPECTED_FEATURES:
            flat = flat[:EXPECTED_FEATURES]

    return np.nan_to_num(flat, nan=0.0, posinf=0.0, neginf=0.0)


def apply_room_calibration(
    empty_prob: float, cur_rssi: float, cur_amp: float
) -> tuple[float, str | None, str]:
    with state_lock:
        active_room = profiles_data.get("active_room")
        sens_name = profiles_data.get("sensitivity", "medium")
        room_cfg = (profiles_data.get("rooms") or {}).get(active_room) if active_room else None

    if not active_room:
        return empty_prob, None, "raw"

    adapter = get_room_adapter(active_room)
    if adapter is not None:
        return empty_prob, active_room, "adapter"

    if not room_cfg:
        return empty_prob, None, "raw"

    preset = SENSITIVITY_PRESETS.get(sens_name, SENSITIVITY_PRESETS["medium"])
    rssi_delta = abs(cur_rssi - float(room_cfg.get("rssi_mean", cur_rssi)))
    amp_delta = abs(cur_amp - float(room_cfg.get("amp_mean", cur_amp)))

    if rssi_delta <= preset["rssi_tol"] and amp_delta <= preset["amp_tol"]:
        if empty_prob >= 0.45:
            empty_prob = max(empty_prob, preset["empty_boost"])

    return empty_prob, active_room, "baseline"


def queue_broadcast(payload: dict[str, Any]) -> None:
    global pending_broadcast
    if event_loop is None or broadcast_event is None or stop_event.is_set():
        return
    pending_broadcast = payload
    try:
        event_loop.call_soon_threadsafe(broadcast_event.set)
    except RuntimeError:
        pass


async def broadcast_loop() -> None:
    global pending_broadcast
    assert broadcast_event is not None
    while not stop_event.is_set():
        await broadcast_event.wait()
        broadcast_event.clear()
        payload = pending_broadcast
        pending_broadcast = None
        if not payload or not ws_clients:
            continue
        msg = json.dumps(payload)
        clients = list(ws_clients)
        results = await asyncio.gather(
            *(ws.send_text(msg) for ws in clients),
            return_exceptions=True,
        )
        for ws, res in zip(clients, results):
            if isinstance(res, Exception):
                ws_clients.discard(ws)


def finish_calibration_locked() -> None:
    room = calib_state["room_name"]
    samples = calib_state["samples"]
    calib_state["active"] = False
    if not room or len(samples) < 5:
        calib_state["last_error"] = "Not enough CSI samples collected."
        return

    rssis = [s[0] for s in samples]
    amps = [s[1] for s in samples]
    profiles_data.setdefault("rooms", {})[room] = {
        "rssi_mean": round(float(np.mean(rssis)), 3),
        "rssi_std": round(float(np.std(rssis)), 3),
        "amp_mean": round(float(np.mean(amps)), 3),
        "amp_std": round(float(np.std(amps)), 3),
        "samples": len(samples),
        "mode": "baseline",
        "calibrated_at": datetime.now(timezone.utc).isoformat(),
    }
    profiles_data["active_room"] = room
    save_profiles_atomic(profiles_data)
    calib_state["last_error"] = None


def udp_worker() -> None:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1024 * 1024)
    sock.bind((UDP_HOST, UDP_PORT))
    sock.settimeout(0.5)

    rssi_win: deque[float] = deque(maxlen=win_size)
    amp_win: deque[np.ndarray] = deque(maxlen=win_size)
    phase_win: deque[np.ndarray] = deque(maxlen=win_size)

    engine = AdaptivePresenceEngine(
        IntelligenceConfig(enter_occ_score=0.58, exit_occ_score=0.36, min_dwell_sec=1.4)
    )
    fitted_room: str | None = None

    committed_state = "ESP OFFLINE"
    committed_passby = False
    last_pkt_mono = 0.0
    esp_online = False
    last_infer = 0.0
    last_emit = 0.0

    try:
        while not stop_event.is_set():
            try:
                data, _ = sock.recvfrom(8192)
            except socket.timeout:
                now_idle = time.monotonic()
                if esp_online and (now_idle - last_pkt_mono) >= ESP_OFFLINE_SEC:
                    esp_online = False
                    committed_state = "ESP OFFLINE"
                    committed_passby = False
                    passby_detector.clear()
                    rssi_win.clear()
                    amp_win.clear()
                    phase_win.clear()
                    ts = datetime.now(timezone.utc).isoformat()
                    with state_lock:
                        latest_status.update(
                            {
                                "state": "ESP OFFLINE",
                                "esp_online": False,
                                "confidence": 0.0,
                                "empty_prob": 0.0,
                                "raw_label": "offline",
                                "raw_confidence": 0.0,
                                "passby_alert": False,
                                "passby_zone": "CLEAR",
                                "passby_score": 0.0,
                                "updated_at": ts,
                            }
                        )
                        off_snap = dict(latest_status)
                    queue_broadcast(off_snap)
                continue
            except OSError:
                break
            except Exception as exc:
                with state_lock:
                    latest_status["last_error"] = str(exc)
                continue

            line = data.decode("utf-8", errors="ignore").strip()
            parsed = parse_csi_line(line)
            if parsed is None:
                with state_lock:
                    latest_status["parse_errors"] += 1
                continue

            rssi, amps, phases = parsed
            cur_amp_mean = float(np.mean(amps))
            now_pkt = time.monotonic()
            last_pkt_mono = now_pkt
            esp_online = True

            pb = passby_detector.update(rssi, amps, phases, now_pkt)

            with state_lock:
                latest_status["esp_online"] = True
                latest_status["packets_received"] += 1
                latest_status["last_error"] = None
                latest_status["passby_enabled"] = bool(passby_cfg["enabled"])
                latest_status["passby_alert"] = pb["active"]
                latest_status["passby_zone"] = "NEAR_1_5M" if pb["active"] else "CLEAR"
                latest_status["passby_score"] = pb["score"]
                latest_status["passby_count"] = pb["count"]
                latest_status["passby_threshold"] = passby_cfg["threshold"]
                if pb["triggered"]:
                    latest_status["passby_last_at"] = datetime.now(timezone.utc).isoformat()

                if calib_state["active"]:
                    if now_pkt <= calib_state["ends_at"]:
                        calib_state["samples"].append((rssi, cur_amp_mean))
                    else:
                        finish_calibration_locked()

                if pb["active"] != committed_passby:
                    committed_passby = pb["active"]
                    pb_snap = dict(latest_status)
                else:
                    pb_snap = None

            if pb_snap is not None:
                queue_broadcast(pb_snap)

            if amp_win and len(amps) != len(amp_win[-1]):
                rssi_win.clear()
                amp_win.clear()
                phase_win.clear()

            rssi_win.append(rssi)
            amp_win.append(amps)
            phase_win.append(phases)

            if len(amp_win) < win_size:
                continue

            now = time.monotonic()
            if (now - last_infer) < INFER_INTERVAL_SEC:
                continue
            last_infer = now

            feat_vec = build_feature_vector(rssi_win, amp_win)

            with state_lock:
                active_room_now = profiles_data.get("active_room")
                sens_now = profiles_data.get("sensitivity", "medium")
                if adapt_state["active"]:
                    r_name = adapt_state["room_name"]
                    kind = adapt_state["kind"]
                    buf = adapt_state["buffers"].setdefault(
                        r_name, {"empty_feats": [], "motion_feats": [], "empty_raw": []}
                    )
                    if time.monotonic() <= adapt_state["ends_at"]:
                        if kind == "empty":
                            buf["empty_feats"].append(feat_vec)
                            buf["empty_raw"].append((rssi, cur_amp_mean))
                        else:
                            buf["motion_feats"].append(feat_vec)
                    else:
                        adapt_state["active"] = False
                empty_buf_copy = list(
                    (adapt_state["buffers"].get(active_room_now) or {}).get("empty_feats", [])
                ) if active_room_now else []

            if active_room_now and active_room_now != fitted_room and len(empty_buf_copy) >= 5:
                engine.fit_empty_baseline(np.vstack(empty_buf_copy))
                fitted_room = active_room_now

            preset = SENSITIVITY_PRESETS.get(sens_now, SENSITIVITY_PRESETS["medium"])
            engine.cfg.enter_occ_score = preset["enter_occ"]
            engine.cfg.exit_occ_score = preset["exit_occ"]
            engine.cfg.min_dwell_sec = preset["dwell"]

            with clf_lock:
                probs = clf.predict_proba(feat_vec.reshape(1, -1))[0]

            rf_empty_prob = float(probs[empty_idx])
            raw_top_idx = int(np.argmax(probs))
            raw_label = str(classes[raw_top_idx])
            raw_conf = round(float(probs[raw_top_idx]) * 100.0, 1)

            empty_prob, cal_room, mode = apply_room_calibration(rf_empty_prob, rssi, cur_amp_mean)
            adapter_empty_prob: float | None = None

            if mode == "adapter" and cal_room:
                ad = get_room_adapter(cal_room)
                if ad is not None:
                    try:
                        x_scaled = ad["scaler"].transform(feat_vec.reshape(1, -1))
                        ad_probs = ad["model"].predict_proba(x_scaled)[0]
                        adapter_empty_prob = float(ad_probs[0])
                        empty_prob = 0.45 * rf_empty_prob + 0.55 * adapter_empty_prob
                    except Exception:
                        mode = "baseline"

            spectral = extract_spectral_motion_features(amp_win, phase_win)
            new_state, conf_pct, empty_pct = engine.step(
                rf_empty_prob=empty_prob,
                adapter_empty_prob=adapter_empty_prob,
                spectral=spectral,
                feat_vec=feat_vec,
                now_ts=now,
            )

            if new_state != committed_state or (now - last_emit) >= PRINT_INTERVAL_SEC:
                ts = datetime.now(timezone.utc).isoformat()
                with state_lock:
                    latest_status.update(
                        {
                            "state": new_state,
                            "esp_online": True,
                            "confidence": conf_pct,
                            "empty_prob": empty_pct,
                            "raw_label": raw_label,
                            "raw_confidence": raw_conf,
                            "active_room": profiles_data.get("active_room"),
                            "calibrated_room": cal_room,
                            "active_mode": mode,
                            "sensitivity": profiles_data.get("sensitivity", "medium"),
                            "calibration_active": bool(calib_state["active"] or adapt_state["active"]),
                            "updated_at": ts,
                        }
                    )
                    snapshot = dict(latest_status)
                    if new_state != committed_state and new_state in {"OCCUPIED", "EMPTY"}:
                        history_log.appendleft(snapshot)
                committed_state = new_state
                last_emit = now
                queue_broadcast(snapshot)
    finally:
        sock.close()


@asynccontextmanager
async def lifespan(_: FastAPI):
    global event_loop, broadcast_event, broadcaster_task, udp_thread
    stop_event.clear()
    event_loop = asyncio.get_running_loop()
    broadcast_event = asyncio.Event()
    broadcaster_task = asyncio.create_task(broadcast_loop())
    udp_thread = threading.Thread(target=udp_worker, name="udp-csi-worker", daemon=True)
    udp_thread.start()
    try:
        yield
    finally:
        stop_event.set()
        if broadcast_event is not None:
            broadcast_event.set()
        if broadcaster_task is not None:
            broadcaster_task.cancel()
            try:
                await broadcaster_task
            except asyncio.CancelledError:
                pass
        if udp_thread is not None and udp_thread.is_alive():
            udp_thread.join(timeout=1.5)


app = FastAPI(title="ESP32 CSI Presence & Adaptive Calibration API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, Any]:
    with state_lock:
        online = bool(latest_status.get("esp_online"))
    return {
        "ok": True,
        "esp_online": online,
        "udp_port": UDP_PORT,
        "expected_features": EXPECTED_FEATURES,
        "win_size": win_size,
        "ws_clients": len(ws_clients),
    }


@app.get("/status")
def get_status() -> dict[str, Any]:
    with state_lock:
        return dict(latest_status)


@app.get("/history")
def get_history() -> list[dict[str, Any]]:
    with state_lock:
        return list(history_log)


@app.get("/profiles")
def get_profiles() -> dict[str, Any]:
    with state_lock:
        rooms_out = {}
        for name, cfg in (profiles_data.get("rooms") or {}).items():
            row = dict(cfg)
            row["has_adapter"] = adapter_file_for(name).exists()
            rooms_out[name] = row
        return {
            "active_room": profiles_data.get("active_room"),
            "sensitivity": profiles_data.get("sensitivity", "medium"),
            "presets": list(SENSITIVITY_PRESETS.keys()),
            "rooms": rooms_out,
        }


@app.post("/profiles/select")
def select_profile(req: ProfileSelectReq) -> dict[str, Any]:
    with state_lock:
        if req.sensitivity is not None:
            if req.sensitivity not in SENSITIVITY_PRESETS:
                raise HTTPException(status_code=400, detail="Invalid sensitivity preset")
            profiles_data["sensitivity"] = req.sensitivity
        if req.room_name is not None:
            clean = req.room_name.strip()
            if clean == "":
                profiles_data["active_room"] = None
            elif clean not in (profiles_data.get("rooms") or {}) and not adapter_file_for(clean).exists():
                raise HTTPException(status_code=404, detail="Room profile not found")
            else:
                profiles_data["active_room"] = clean
        save_profiles_atomic(profiles_data)
        latest_status["active_room"] = profiles_data.get("active_room")
        latest_status["sensitivity"] = profiles_data.get("sensitivity", "medium")
        return {
            "active_room": profiles_data.get("active_room"),
            "sensitivity": profiles_data.get("sensitivity", "medium"),
            "presets": list(SENSITIVITY_PRESETS.keys()),
            "rooms": {
                name: {**dict(cfg), "has_adapter": adapter_file_for(name).exists()}
                for name, cfg in (profiles_data.get("rooms") or {}).items()
            },
        }


@app.post("/calibrate/start")
def start_calibration(req: CalibrateStartReq) -> dict[str, Any]:
    room = req.room_name.strip()
    with state_lock:
        if calib_state["active"] or adapt_state["active"]:
            raise HTTPException(status_code=409, detail="Calibration already in progress")
        if req.sensitivity:
            if req.sensitivity not in SENSITIVITY_PRESETS:
                raise HTTPException(status_code=400, detail="Invalid sensitivity preset")
            profiles_data["sensitivity"] = req.sensitivity
            save_profiles_atomic(profiles_data)

        calib_state["active"] = True
        calib_state["room_name"] = room
        calib_state["ends_at"] = time.monotonic() + req.seconds
        calib_state["samples"] = []
        calib_state["last_error"] = None

    return {"ok": True, "room_name": room, "seconds": req.seconds}


@app.get("/calibrate/status")
def calibration_status() -> dict[str, Any]:
    with state_lock:
        if calib_state["active"] and time.monotonic() > calib_state["ends_at"]:
            finish_calibration_locked()
        rem = max(0.0, calib_state["ends_at"] - time.monotonic()) if calib_state["active"] else 0.0
        return {
            "active": calib_state["active"],
            "room_name": calib_state["room_name"],
            "remaining_sec": round(rem, 1),
            "samples_collected": len(calib_state["samples"]),
            "last_error": calib_state["last_error"],
        }


@app.post("/adapt/record")
def start_adapt_record(req: AdaptRecordReq) -> dict[str, Any]:
    room = req.room_name.strip()
    with state_lock:
        if calib_state["active"] or adapt_state["active"]:
            raise HTTPException(status_code=409, detail="Another capture is already active")
        buf = adapt_state["buffers"].setdefault(
            room, {"empty_feats": [], "motion_feats": [], "empty_raw": []}
        )
        if req.kind == "empty":
            buf["empty_feats"] = []
            buf["empty_raw"] = []
        else:
            buf["motion_feats"] = []

        adapt_state["active"] = True
        adapt_state["room_name"] = room
        adapt_state["kind"] = req.kind
        adapt_state["ends_at"] = time.monotonic() + req.seconds

    return {"ok": True, "room_name": room, "kind": req.kind, "seconds": req.seconds}


@app.get("/adapt/status")
def get_adapt_status(room_name: str = "") -> dict[str, Any]:
    room = room_name.strip()
    with state_lock:
        if adapt_state["active"] and time.monotonic() > adapt_state["ends_at"]:
            adapt_state["active"] = False
        target = room or adapt_state.get("room_name") or ""
        buf = adapt_state["buffers"].get(target, {"empty_feats": [], "motion_feats": []})
        rem = max(0.0, adapt_state["ends_at"] - time.monotonic()) if adapt_state["active"] else 0.0
        return {
            "active": adapt_state["active"],
            "active_kind": adapt_state["kind"] if adapt_state["active"] else None,
            "room_name": target,
            "remaining_sec": round(rem, 1),
            "empty_windows": len(buf.get("empty_feats", [])),
            "motion_windows": len(buf.get("motion_feats", [])),
            "last_result": adapt_state["last_result"],
        }


@app.post("/adapt/build")
def build_room_adapter(req: AdaptBuildReq) -> dict[str, Any]:
    room = req.room_name.strip()
    with state_lock:
        if adapt_state["active"]:
            raise HTTPException(status_code=409, detail="Wait for active recording to finish")
        if req.sensitivity and req.sensitivity in SENSITIVITY_PRESETS:
            profiles_data["sensitivity"] = req.sensitivity

        buf = adapt_state["buffers"].get(room)
        if not buf or len(buf.get("empty_feats", [])) < 5:
            raise HTTPException(status_code=400, detail="Pehle Record Empty (15s) complete karein.")

        empty_X = np.vstack(buf["empty_feats"])
        empty_raw = buf.get("empty_raw", [])
        motion_list = buf.get("motion_feats", [])

    rssis = [x[0] for x in empty_raw] if empty_raw else [0.0]
    amps = [x[1] for x in empty_raw] if empty_raw else [0.0]
    base_entry = {
        "rssi_mean": round(float(np.mean(rssis)), 3),
        "rssi_std": round(float(np.std(rssis)), 3),
        "amp_mean": round(float(np.mean(amps)), 3),
        "amp_std": round(float(np.std(amps)), 3),
        "samples": len(empty_raw) or len(empty_X),
        "mode": "baseline",
        "calibrated_at": datetime.now(timezone.utc).isoformat(),
    }

    use_fallback = False
    reason = ""

    if len(motion_list) < 5:
        use_fallback = True
        reason = "Motion samples kam thay, is liye Empty-Baseline + Base RF model active kar diya gaya."
    else:
        motion_X = np.vstack(motion_list)
        empty_center = np.mean(empty_X, axis=0)
        motion_center = np.mean(motion_X, axis=0)
        empty_spread = float(np.mean(np.std(empty_X, axis=0))) + 1e-6
        sep_ratio = float(
            np.linalg.norm(motion_center - empty_center) / (math.sqrt(empty_X.shape[1]) * empty_spread)
        )

        if sep_ratio < 0.35:
            use_fallback = True
            reason = (
                f"Empty aur Motion readings almost same thin (separation={sep_ratio:.2f}), "
                "is liye safe Empty-Baseline + Base RF model par shift kar diya gaya."
            )

    if use_fallback:
        ap = adapter_file_for(room)
        if ap.exists():
            ap.unlink(missing_ok=True)
        with state_lock:
            loaded_adapters.pop(room, None)
            profiles_data.setdefault("rooms", {})[room] = base_entry
            profiles_data["active_room"] = room
            save_profiles_atomic(profiles_data)
            result = {"ok": True, "mode": "baseline_fallback", "room_name": room, "message": reason}
            adapt_state["last_result"] = result
        return result

    X = np.vstack([empty_X, motion_X])
    y = np.array([0] * len(empty_X) + [1] * len(motion_X), dtype=np.int64)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    adapter_clf = LogisticRegression(C=0.5, max_iter=300)
    adapter_clf.fit(X_scaled, y)

    payload = {
        "room_name": room,
        "scaler": scaler,
        "model": adapter_clf,
        "empty_windows": len(empty_X),
        "motion_windows": len(motion_X),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    joblib.dump(payload, adapter_file_for(room))

    base_entry["mode"] = "adapter"
    base_entry["motion_windows"] = len(motion_X)

    with state_lock:
        loaded_adapters[room] = payload
        profiles_data.setdefault("rooms", {})[room] = base_entry
        profiles_data["active_room"] = room
        save_profiles_atomic(profiles_data)
        result = {
            "ok": True,
            "mode": "adapter",
            "room_name": room,
            "message": f"'{room}' ka Room Adapter active ho gaya ({len(empty_X)} empty + {len(motion_X)} motion windows).",
        }
        adapt_state["last_result"] = result
    return result


@app.post("/passby/config")
def set_passby_config(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    with state_lock:
        if "enabled" in payload:
            passby_cfg["enabled"] = bool(payload["enabled"])
            if not passby_cfg["enabled"]:
                passby_detector.clear()
        if "threshold" in payload:
            passby_cfg["threshold"] = round(float(np.clip(float(payload["threshold"]), 1.2, 6.0)), 2)
        if "cooldown_sec" in payload:
            passby_cfg["cooldown_sec"] = round(float(np.clip(float(payload["cooldown_sec"]), 0.5, 15.0)), 1)
        latest_status["passby_enabled"] = bool(passby_cfg["enabled"])
        latest_status["passby_threshold"] = passby_cfg["threshold"]
        if not passby_cfg["enabled"]:
            latest_status["passby_alert"] = False
            latest_status["passby_zone"] = "CLEAR"
        snap = dict(latest_status)
    queue_broadcast(snap)
    return dict(passby_cfg)


@app.post("/passby/clear")
def clear_passby_alert() -> dict[str, Any]:
    passby_detector.clear()
    with state_lock:
        latest_status["passby_alert"] = False
        latest_status["passby_zone"] = "CLEAR"
        snap = dict(latest_status)
    queue_broadcast(snap)
    return {"ok": True}


@app.websocket("/ws/live")
async def ws_live(websocket: WebSocket) -> None:
    await websocket.accept()
    ws_clients.add(websocket)
    try:
        with state_lock:
            snapshot = dict(latest_status)
        await websocket.send_text(json.dumps(snapshot))
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        pass
    except Exception:
        pass
    finally:
        ws_clients.discard(websocket)


# python -m uvicorn api_server:app --host 0.0.0.0 --port 8000

