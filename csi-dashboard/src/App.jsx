import { useCallback, useEffect, useMemo, useRef, useState } from "react";

const API_BASE = import.meta.env.VITE_API_BASE || "http://192.168.0.108:8000";
const WS_URL = import.meta.env.VITE_WS_URL || "ws://192.168.0.108:8000/ws/live";

let sharedAudioCtx = null;

async function playAlertTone(kind = "occupied") {
  try {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return;

    if (!sharedAudioCtx || sharedAudioCtx.state === "closed") {
      sharedAudioCtx = new AudioCtx();
    }
    if (sharedAudioCtx.state === "suspended") {
      await sharedAudioCtx.resume();
    }

    const ctx = sharedAudioCtx;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = kind === "passby" ? "triangle" : "sine";
    osc.frequency.value = kind === "passby" ? 880 : kind === "occupied" ? 660 : 440;

    const now = ctx.currentTime;
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.exponentialRampToValueAtTime(0.2, now + 0.03);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + (kind === "passby" ? 0.25 : 0.42));

    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start(now);
    osc.stop(now + (kind === "passby" ? 0.26 : 0.44));
  } catch {
    // Ignore autoplay restrictions
  }
}

function csvSafe(val) {
  const str = String(val ?? "");
  const neutralized = /^[=+\-@\t\r]/.test(str) ? `'${str}` : str;
  return JSON.stringify(neutralized);
}

function Sparkline({ series }) {
  const width = 360;
  const height = 78;

  const { occPath, emptyPath, areaPath } = useMemo(() => {
    if (!series.length) {
      return { occPath: "", emptyPath: "", areaPath: "" };
    }
    const n = series.length;
    const step = n > 1 ? width / (n - 1) : width;

    const occPts = series.map((v, i) => {
      const occ = Math.max(0, Math.min(100, 100 - v));
      const x = i * step;
      const y = height - (occ / 100) * (height - 12) - 6;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    });

    const emptyPts = series.map((v, i) => {
      const emp = Math.max(0, Math.min(100, v));
      const x = i * step;
      const y = height - (emp / 100) * (height - 12) - 6;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    });

    return {
      occPath: `M ${occPts.join(" L ")}`,
      emptyPath: `M ${emptyPts.join(" L ")}`,
      areaPath: `M ${occPts.join(" L ")} L ${width},${height} L 0,${height} Z`,
    };
  }, [series]);

  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      className="sparkline"
      role="img"
      aria-label="Live occupancy and empty probability sparkline"
    >
      <defs>
        <linearGradient id="occFill" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor="rgba(248, 113, 113, 0.35)" />
          <stop offset="100%" stopColor="rgba(248, 113, 113, 0.0)" />
        </linearGradient>
      </defs>
      <line x1="0" y1={height / 2} x2={width} y2={height / 2} className="grid-line" />
      {areaPath && <path d={areaPath} fill="url(#occFill)" />}
      {emptyPath && <path d={emptyPath} className="line-empty" fill="none" />}
      {occPath && <path d={occPath} className="line-occ" fill="none" />}
    </svg>
  );
}

function PassByCard({ status, onAfterAction }) {
  const active = Boolean(status.passby_alert);
  const enabled = status.passby_enabled !== false;

  async function toggleEnabled() {
    try {
      await fetch(`${API_BASE}/passby/config`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ enabled: !enabled }),
      });
      onAfterAction?.();
    } catch {
      // Ignore transient errors
    }
  }

  async function clearAlert() {
    try {
      await fetch(`${API_BASE}/passby/clear`, { method: "POST" });
      onAfterAction?.();
    } catch {
      // Ignore transient errors
    }
  }

  return (
    <section className={`card full passby-card ${active ? "passby-triggered" : ""}`}>
      <div className="section-head wrap">
        <div>
          <h2>Pass-By Proximity Mode (~1.5m)</h2>
          <p className="meta">Separate alert — jab koi sensor ke qareeb se guzray</p>
        </div>
        <div className="log-controls">
          <span className={`badge ${active ? "warn" : "ok"}`}>
            {active ? "PASS-BY DETECTED" : enabled ? "WATCHING" : "OFF"}
          </span>
          <button type="button" className="chip" onClick={toggleEnabled}>
            {enabled ? "Disable" : "Enable"}
          </button>
          {active && (
            <button type="button" className="chip" onClick={clearAlert}>
              Clear Alert
            </button>
          )}
        </div>
      </div>

      {active ? (
        <div className="passby-banner" role="alert">
          <strong>Alert:</strong> Is ke paas (~1.5m) se koi guzra hai!
          <span>
            {" "}
            · Score: {status.passby_score ?? 0}% · Total: {status.passby_count ?? 0}
          </span>
        </div>
      ) : (
        <p className="meta">
          Last pass-by:{" "}
          <strong>
            {status.passby_last_at
              ? new Date(status.passby_last_at).toLocaleTimeString()
              : "Abhi koi nahi"}
          </strong>{" "}
          · Count: <strong>{status.passby_count ?? 0}</strong> · Threshold:{" "}
          <strong>{status.passby_threshold ?? 2.35}</strong>
        </p>
      )}
    </section>
  );
}

export default function App() {
  const [status, setStatus] = useState({
    state: "UNKNOWN",
    confidence: 0,
    empty_prob: 0,
    raw_label: "none",
    raw_confidence: 0,
    packets_received: 0,
    parse_errors: 0,
    last_error: null,
    active_room: null,
    calibrated_room: null,
    active_mode: "raw",
    sensitivity: "medium",
    calibration_active: false,
    passby_enabled: true,
    passby_alert: false,
    passby_zone: "CLEAR",
    passby_score: 0,
    passby_count: 0,
    passby_threshold: 2.35,
    passby_last_at: null,
    updated_at: null,
  });

  const [history, setHistory] = useState([]);
  const [profiles, setProfiles] = useState({
    active_room: null,
    sensitivity: "medium",
    presets: ["low", "medium", "high"],
    rooms: {},
  });

  const [roomName, setRoomName] = useState("Room 1");
  const [seconds, setSeconds] = useState(15);
  const [sensitivity, setSensitivity] = useState("medium");

  const [calibStatus, setCalibStatus] = useState(null);
  const [calibratingBusy, setCalibratingBusy] = useState(false);

  const [adaptStatus, setAdaptStatus] = useState({
    active: false,
    active_kind: null,
    remaining_sec: 0,
    empty_windows: 0,
    motion_windows: 0,
    last_result: null,
  });
  const [adaptBusy, setAdaptBusy] = useState(false);

  const [wsConnected, setWsConnected] = useState(false);
  const [paused, setPaused] = useState(false);
  const [soundAlerts, setSoundAlerts] = useState(false);
  const [message, setMessage] = useState("");
  const [filterState, setFilterState] = useState("ALL");
  const [emptySeries, setEmptySeries] = useState([]);
  const [pktRate, setPktRate] = useState(0);

  const isMountedRef = useRef(true);
  const calibTimer = useRef(null);
  const adaptTimer = useRef(null);
  const flushTimer = useRef(null);
  const queuedPayloadRef = useRef(null);
  const prevStateRef = useRef("UNKNOWN");
  const prevPassbyRef = useRef(false);
  const lastPktSampleRef = useRef({ count: 0, time: Date.now() });
  const pausedRef = useRef(false);
  const soundRef = useRef(false);
  const wsConnectedRef = useRef(false);
  const roomNameRef = useRef(roomName);

  pausedRef.current = paused;
  soundRef.current = soundAlerts;
  wsConnectedRef.current = wsConnected;
  roomNameRef.current = roomName;

  const fetchProfiles = useCallback(async (signal) => {
    try {
      const res = await fetch(`${API_BASE}/profiles`, { signal });
      if (!res.ok || !isMountedRef.current) return;
      const data = await res.json();
      if (!isMountedRef.current) return;
      setProfiles(data);
      if (data.sensitivity) setSensitivity(data.sensitivity);
    } catch {
      // Ignore transient/aborted errors
    }
  }, []);

  const fetchHistory = useCallback(async (signal) => {
    try {
      const res = await fetch(`${API_BASE}/history`, { signal });
      if (!res.ok || !isMountedRef.current) return;
      const data = await res.json();
      if (Array.isArray(data) && isMountedRef.current) setHistory(data);
    } catch {
      // Ignore transient/aborted errors
    }
  }, []);

  const fetchAdaptStatus = useCallback(async (targetRoom = roomNameRef.current, signal) => {
    try {
      const q = encodeURIComponent(String(targetRoom || "").trim());
      const res = await fetch(`${API_BASE}/adapt/status?room_name=${q}`, { signal });
      if (!res.ok || !isMountedRef.current) return;
      const data = await res.json();
      if (isMountedRef.current) setAdaptStatus(data);
    } catch {
      // Ignore transient/aborted errors
    }
  }, []);

  const flushPayload = useCallback(() => {
    flushTimer.current = null;
    const payload = queuedPayloadRef.current;
    queuedPayloadRef.current = null;
    if (!payload || !isMountedRef.current || pausedRef.current) return;

    const nowMs = Date.now();
    const prevSample = lastPktSampleRef.current;
    const dtSec = (nowMs - prevSample.time) / 1000;
    if (dtSec >= 0.8 && typeof payload.packets_received === "number") {
      const rate = Math.max(0, (payload.packets_received - prevSample.count) / dtSec);
      setPktRate(Number(rate.toFixed(1)));
      lastPktSampleRef.current = { count: payload.packets_received, time: nowMs };
    }

    if (typeof payload.empty_prob === "number") {
      const val = Number(payload.empty_prob);
      setEmptySeries((prev) => (prev[prev.length - 1] === val ? prev : [...prev.slice(-47), val]));
    }

    const nextPassby = Boolean(payload.passby_alert);
    if (nextPassby && !prevPassbyRef.current && soundRef.current) {
      playAlertTone("passby");
    }
    prevPassbyRef.current = nextPassby;

    if (
      prevStateRef.current !== "UNKNOWN" &&
      prevStateRef.current !== payload.state &&
      payload.state !== "UNKNOWN"
    ) {
      fetchHistory();
      if (soundRef.current && !nextPassby) {
        playAlertTone(payload.state === "OCCUPIED" ? "occupied" : "empty");
      }
    }
    if (payload.state && payload.state !== "UNKNOWN") {
      prevStateRef.current = payload.state;
    }

    setStatus((prev) => ({ ...prev, ...payload }));
  }, [fetchHistory]);

  const applyIncomingPayload = useCallback(
    (payload) => {
      if (!isMountedRef.current || pausedRef.current || !payload) return;
      queuedPayloadRef.current = payload;
      if (!flushTimer.current) {
        flushTimer.current = setTimeout(flushPayload, 120);
      }
    },
    [flushPayload]
  );

  const fetchStatus = useCallback(
    async (signal) => {
      try {
        const res = await fetch(`${API_BASE}/status`, { signal });
        if (!res.ok || !isMountedRef.current) return;
        const data = await res.json();
        applyIncomingPayload(data);
      } catch {
        // Ignore transient/aborted errors
      }
    },
    [applyIncomingPayload]
  );

  useEffect(() => {
    isMountedRef.current = true;
    const controller = new AbortController();

    fetchStatus(controller.signal);
    fetchHistory(controller.signal);
    fetchProfiles(controller.signal);
    fetchAdaptStatus(roomNameRef.current, controller.signal);

    let socket = null;
    let reconnectTimer = null;
    let reconnectDelay = 1200;
    let closed = false;

    const connectWs = () => {
      if (closed) return;
      try {
        socket = new WebSocket(WS_URL);
      } catch {
        reconnectTimer = setTimeout(connectWs, reconnectDelay);
        reconnectDelay = Math.min(8000, reconnectDelay * 1.5);
        return;
      }

      socket.onopen = () => {
        if (!isMountedRef.current) return;
        reconnectDelay = 1200;
        setWsConnected(true);
      };
      socket.onclose = () => {
        if (!isMountedRef.current) return;
        setWsConnected(false);
        if (!closed) {
          reconnectTimer = setTimeout(connectWs, reconnectDelay);
          reconnectDelay = Math.min(8000, reconnectDelay * 1.5);
        }
      };
      socket.onerror = () => {
        if (isMountedRef.current) setWsConnected(false);
      };
      socket.onmessage = (event) => {
        try {
          applyIncomingPayload(JSON.parse(event.data));
        } catch {
          // Ignore malformed frame
        }
      };
    };

    connectWs();

    const fallbackPoll = setInterval(() => {
      if (!pausedRef.current && !wsConnectedRef.current) {
        fetchStatus(controller.signal);
      }
    }, 2500);

    return () => {
      closed = true;
      isMountedRef.current = false;
      controller.abort();
      clearTimeout(reconnectTimer);
      clearInterval(fallbackPoll);
      if (flushTimer.current) clearTimeout(flushTimer.current);
      if (calibTimer.current) clearInterval(calibTimer.current);
      if (adaptTimer.current) clearInterval(adaptTimer.current);
      if (socket && (socket.readyState === WebSocket.OPEN || socket.readyState === WebSocket.CONNECTING)) {
        socket.close();
      }
    };
  }, [applyIncomingPayload, fetchAdaptStatus, fetchHistory, fetchProfiles, fetchStatus]);

  async function toggleSound() {
    const next = !soundAlerts;
    setSoundAlerts(next);
    if (next) {
      await playAlertTone("empty");
    }
  }

  async function startOneClickCalibration(e) {
    e.preventDefault();
    const cleanName = roomName.trim();
    if (!cleanName) {
      setMessage("Room ka naam likho.");
      return;
    }

    const dur = Math.max(5, Math.min(120, Number(seconds) || 15));
    setCalibratingBusy(true);
    setCalibStatus({ active: true, remaining_sec: dur, samples_collected: 0 });
    setMessage(`"${cleanName}" ke liye 1-click empty calibration shuru.`);

    try {
      const res = await fetch(`${API_BASE}/calibrate/start`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ room_name: cleanName, seconds: dur, sensitivity }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Calibration start failed");

      if (calibTimer.current) clearInterval(calibTimer.current);
      calibTimer.current = setInterval(async () => {
        try {
          const stRes = await fetch(`${API_BASE}/calibrate/status`);
          const st = await stRes.json();
          if (!isMountedRef.current) return;
          setCalibStatus(st);
          if (!st.active) {
            clearInterval(calibTimer.current);
            calibTimer.current = null;
            setCalibratingBusy(false);
            await fetchProfiles();
            await fetchStatus();
            setMessage(
              st.last_error
                ? `Error: ${st.last_error}`
                : `"${cleanName}" calibrated (${st.samples_collected} samples).`
            );
          }
        } catch {
          // Keep polling
        }
      }, 750);
    } catch (err) {
      if (calibTimer.current) {
        clearInterval(calibTimer.current);
        calibTimer.current = null;
      }
      setCalibratingBusy(false);
      setMessage(err.message || "Calibration failed");
    }
  }

  async function recordAdaptKind(kind) {
    const cleanName = roomName.trim();
    if (!cleanName) {
      setMessage("Room ka naam likho.");
      return;
    }
    const dur = Math.max(5, Math.min(90, Number(seconds) || 15));
    setAdaptBusy(true);
    setAdaptStatus((prev) => ({ ...prev, active: true, active_kind: kind, remaining_sec: dur }));
    setMessage(
      kind === "empty"
        ? `"${cleanName}" ke liye Empty (${dur}s) record ho raha hai — room khali rakho.`
        : `"${cleanName}" ke liye Motion (${dur}s) record ho raha hai — room mein normal chalo.`
    );

    try {
      const res = await fetch(`${API_BASE}/adapt/record`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ room_name: cleanName, kind, seconds: dur }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Recording failed");

      if (adaptTimer.current) clearInterval(adaptTimer.current);
      adaptTimer.current = setInterval(async () => {
        try {
          const q = encodeURIComponent(cleanName);
          const stRes = await fetch(`${API_BASE}/adapt/status?room_name=${q}`);
          const st = await stRes.json();
          if (!isMountedRef.current) return;
          setAdaptStatus(st);
          if (!st.active) {
            clearInterval(adaptTimer.current);
            adaptTimer.current = null;
            setAdaptBusy(false);
            setMessage(
              `${kind.toUpperCase()} capture complete (${
                kind === "empty" ? st.empty_windows : st.motion_windows
              } windows).`
            );
          }
        } catch {
          // Keep polling
        }
      }, 750);
    } catch (err) {
      if (adaptTimer.current) {
        clearInterval(adaptTimer.current);
        adaptTimer.current = null;
      }
      setAdaptBusy(false);
      setMessage(err.message || "Capture start nahi ho saka.");
    }
  }

  async function buildRoomAdapter() {
    const cleanName = roomName.trim();
    if (!cleanName) {
      setMessage("Room ka naam likho.");
      return;
    }
    setAdaptBusy(true);
    setMessage("");
    try {
      const res = await fetch(`${API_BASE}/adapt/build`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ room_name: cleanName, sensitivity }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Adapt build failed");
      await fetchProfiles();
      await fetchStatus();
      await fetchAdaptStatus(cleanName);
      setMessage(data.message || "Room adaptation complete.");
    } catch (err) {
      setMessage(err.message || "Adapt Room fail ho gaya.");
    } finally {
      if (isMountedRef.current) setAdaptBusy(false);
    }
  }

  async function handleSelectRoom(nextRoom) {
    setMessage("");
    try {
      const res = await fetch(`${API_BASE}/profiles/select`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ room_name: nextRoom }),
      });
      if (!res.ok) return;
      if (nextRoom) {
        setRoomName(nextRoom);
        roomNameRef.current = nextRoom;
      }
      await fetchProfiles();
      await fetchStatus();
      if (nextRoom) await fetchAdaptStatus(nextRoom);
      setMessage(nextRoom ? `Active room: ${nextRoom}` : "Raw model mode active.");
    } catch {
      setMessage("Room switch nahi ho saka.");
    }
  }

  async function handleSensitivityChange(nextSens) {
    setSensitivity(nextSens);
    setMessage("");
    try {
      const res = await fetch(`${API_BASE}/profiles/select`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ sensitivity: nextSens }),
      });
      if (!res.ok) return;
      await fetchProfiles();
      await fetchStatus();
    } catch {
      setMessage("Sensitivity update nahi ho saki.");
    }
  }

  function exportHistory(format = "json") {
    const rows = filteredHistory;
    if (!rows.length) return;
    let content = "";
    let mime = "application/json";
    let ext = "json";

    if (format === "csv") {
      const headers = [
        "state",
        "confidence",
        "empty_prob",
        "raw_label",
        "active_room",
        "active_mode",
        "passby_alert",
        "passby_count",
        "packets_received",
        "updated_at",
      ];
      content = [
        headers.join(","),
        ...rows.map((r) => headers.map((h) => csvSafe(r[h])).join(",")),
      ].join("\n");
      mime = "text/csv;charset=utf-8";
      ext = "csv";
    } else {
      content = JSON.stringify(rows, null, 2);
    }

    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `csi-transitions.${ext}`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  const busy = calibratingBusy || adaptBusy;
  const roomKeys = useMemo(() => Object.keys(profiles.rooms || {}), [profiles]);
  const isOccupied = status.state === "OCCUPIED";
  const isEmpty = status.state === "EMPTY";

  const filteredHistory = useMemo(() => {
    if (filterState === "ALL") return history;
    return history.filter((h) => h.state === filterState);
  }, [history, filterState]);

  const calibProgress = useMemo(() => {
    if (!calibratingBusy || !calibStatus) return 0;
    const dur = Math.max(1, Number(seconds) || 15);
    const rem = Math.max(0, Number(calibStatus.remaining_sec) || 0);
    return Math.max(5, Math.min(100, Math.round(((dur - rem) / dur) * 100)));
  }, [calibratingBusy, calibStatus, seconds]);

  const errorRate = useMemo(() => {
    const total = (status.packets_received || 0) + (status.parse_errors || 0);
    if (!total) return "0.0%";
    return `${(((status.parse_errors || 0) / total) * 100).toFixed(1)}%`;
  }, [status.packets_received, status.parse_errors]);

  return (
    <div className="page">
      <header className="header">
        <div className="brand">
          <h1>CSI Presence OS</h1>
          <p className="subtitle hide-mobile">
            ESP32-S3 spatial telemetry · 1-click baseline & adaptive room profiles
          </p>
        </div>
        <div className="header-actions">
          <button
            type="button"
            className={`chip ${soundAlerts ? "active" : ""}`}
            onClick={toggleSound}
          >
            {soundAlerts ? "Sound ON" : "Sound OFF"}
          </button>
          <button
            type="button"
            className={`chip ${paused ? "warn-chip" : ""}`}
            onClick={() => setPaused((v) => !v)}
          >
            {paused ? "Resume" : "Pause"}
          </button>
          <span className={`badge ${wsConnected ? "ok" : "warn"}`}>
            {wsConnected ? "LIVE WS" : "RETRY"}
          </span>
        </div>
      </header>

      {roomKeys.length > 0 && (
        <nav className="room-strip" aria-label="Quick room switcher">
          <button
            type="button"
            className={`room-chip ${!profiles.active_room ? "selected" : ""}`}
            onClick={() => handleSelectRoom("")}
          >
            Raw Model
          </button>
          {roomKeys.map((name) => (
            <button
              key={name}
              type="button"
              className={`room-chip ${profiles.active_room === name ? "selected" : ""}`}
              onClick={() => handleSelectRoom(name)}
            >
              {name} {profiles.rooms[name]?.has_adapter ? "· ADJ" : ""}
            </button>
          ))}
        </nav>
      )}

      <main className="grid">
        <PassByCard status={status} onAfterAction={() => fetchStatus()} />

        <section className={`card hero ${isOccupied ? "occupied" : isEmpty ? "empty" : ""}`}>
          <div className="hero-top">
            <div className="radar-wrap">
              <span className={`radar-dot ${isOccupied ? "occ" : isEmpty ? "emp" : ""}`} />
              <span className="label">Spatial Presence</span>
            </div>
            <span className="pill">
              {status.active_room || "Unprofiled"} · {(status.active_mode || "raw").toUpperCase()} ·{" "}
              {(status.sensitivity || "medium").toUpperCase()}
            </span>
          </div>

          <div className="hero-main">
            <div>
              <div className="state-text">{status.state}</div>
              <p className="meta">
                Raw: <strong>{status.raw_label}</strong> ({status.raw_confidence}%) · Updated:{" "}
                {status.updated_at ? new Date(status.updated_at).toLocaleTimeString() : "—"}
              </p>
            </div>
            <div className="conf-ring">
              <span>CONF</span>
              <strong>{status.confidence ?? 0}%</strong>
            </div>
          </div>

          <div className="prob-bar-wrap">
            <div className="prob-labels">
              <span>Occupied {Math.max(0, 100 - (status.empty_prob ?? 0)).toFixed(1)}%</span>
              <span>Empty {status.empty_prob ?? 0}%</span>
            </div>
            <div className="prob-track">
              <div
                className="prob-fill"
                style={{ width: `${Math.max(0, Math.min(100, 100 - (status.empty_prob ?? 0)))}%` }}
              />
            </div>
          </div>

          <div className="chart-box">
            <div className="chart-head">
              <span>Rolling Telemetry (Red: Occupied · Cyan: Empty)</span>
              <span>{pktRate} pkt/s</span>
            </div>
            <Sparkline series={emptySeries} />
          </div>

          <div className="metrics">
            <div>
              <span>Packets</span>
              <strong>{status.packets_received ?? 0}</strong>
            </div>
            <div>
              <span>Rate</span>
              <strong>{pktRate}/s</strong>
            </div>
            <div>
              <span>Errors</span>
              <strong>{status.parse_errors ?? 0}</strong>
            </div>
            <div>
              <span>Err Ratio</span>
              <strong>{errorRate}</strong>
            </div>
          </div>
        </section>

        <section className="card">
          <div className="section-head">
            <h2>Room Calibration & Quick Adapt</h2>
            <span className="pill">{(status.active_mode || "raw").toUpperCase()}</span>
          </div>

          <form onSubmit={startOneClickCalibration} className="form">
            <label>
              Room Name
              <input
                type="text"
                value={roomName}
                onChange={(e) => setRoomName(e.target.value)}
                onBlur={() => fetchAdaptStatus(roomName)}
                placeholder="e.g. Drawing Room"
                disabled={busy}
              />
            </label>

            <div className="row">
              <label>
                Duration (sec)
                <input
                  type="number"
                  min={5}
                  max={120}
                  value={seconds}
                  onChange={(e) => setSeconds(e.target.value)}
                  disabled={busy}
                />
              </label>

              <label>
                Sensitivity
                <select
                  value={sensitivity}
                  onChange={(e) => handleSensitivityChange(e.target.value)}
                  disabled={busy}
                >
                  {(profiles.presets || ["low", "medium", "high"]).map((p) => (
                    <option key={p} value={p}>
                      {p.toUpperCase()}
                    </option>
                  ))}
                </select>
              </label>
            </div>

            {calibratingBusy && (
              <div className="calib-progress">
                <div className="prob-labels">
                  <span>Capturing empty baseline…</span>
                  <span>
                    {calibStatus?.remaining_sec ?? seconds}s · {calibProgress}%
                  </span>
                </div>
                <div className="prob-track">
                  <div className="prob-fill calib" style={{ width: `${calibProgress}%` }} />
                </div>
              </div>
            )}

            <button type="submit" className="btn" disabled={busy}>
              {calibratingBusy ? "Calibrating Room…" : "Calibrate Empty Room (1-Click)"}
            </button>
          </form>

          <div className="profiles">
            <div className="section-head">
              <h2>2-Step Quick Adapt (Auto-Fallback)</h2>
              <span className="pill">
                E:{adaptStatus.empty_windows ?? 0} · M:{adaptStatus.motion_windows ?? 0}
              </span>
            </div>

            <div className="row">
              <button
                type="button"
                className="chip"
                disabled={busy}
                onClick={() => recordAdaptKind("empty")}
              >
                {adaptBusy && adaptStatus.active_kind === "empty"
                  ? `Empty (${adaptStatus.remaining_sec}s)`
                  : "1. Record Empty"}
              </button>
              <button
                type="button"
                className="chip"
                disabled={busy}
                onClick={() => recordAdaptKind("motion")}
              >
                {adaptBusy && adaptStatus.active_kind === "motion"
                  ? `Motion (${adaptStatus.remaining_sec}s)`
                  : "2. Record Motion"}
              </button>
            </div>

            <button
              type="button"
              className="btn"
              style={{ marginTop: 10 }}
              disabled={busy || (adaptStatus.empty_windows ?? 0) < 5}
              onClick={buildRoomAdapter}
            >
              3. Adapt Room (Fallback to Baseline if Same)
            </button>

            {adaptStatus.last_result?.message && (
              <p className="meta" style={{ marginTop: 8 }}>
                Last Adapt: {adaptStatus.last_result.message}
              </p>
            )}
          </div>

          <div className="profiles">
            <label>
              Saved Room Profiles
              <select
                value={profiles.active_room || ""}
                onChange={(e) => handleSelectRoom(e.target.value)}
                disabled={busy}
              >
                <option value="">None (Raw Model Only)</option>
                {roomKeys.map((name) => (
                  <option key={name} value={name}>
                    {name} ({profiles.rooms[name]?.samples ?? 0} samples
                    {profiles.rooms[name]?.has_adapter ? ", adapter" : ", baseline"})
                  </option>
                ))}
              </select>
            </label>
          </div>

          {message && <p className="msg">{message}</p>}
        </section>

        <section className="card full">
          <div className="section-head wrap">
            <h2>Transition Log</h2>
            <div className="log-controls">
              <div className="seg">
                {["ALL", "OCCUPIED", "EMPTY"].map((f) => (
                  <button
                    key={f}
                    type="button"
                    className={filterState === f ? "active" : ""}
                    onClick={() => setFilterState(f)}
                  >
                    {f}
                  </button>
                ))}
              </div>
              <button type="button" className="chip" onClick={() => exportHistory("csv")}>
                CSV
              </button>
              <button type="button" className="chip" onClick={() => exportHistory("json")}>
                JSON
              </button>
            </div>
          </div>

          {filteredHistory.length === 0 ? (
            <p className="meta">Is filter ke mutabiq koi state transition nahi mila.</p>
          ) : (
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>State</th>
                    <th>Confidence</th>
                    <th>Raw Label</th>
                    <th>Room</th>
                    <th>Mode</th>
                    <th>Time</th>
                  </tr>
                </thead>
                <tbody>
                  {filteredHistory.slice(0, 20).map((item, idx) => (
                    <tr key={`${item.updated_at}-${idx}`}>
                      <td>
                        <span className={`dot-tag ${item.state === "OCCUPIED" ? "occ" : "emp"}`}>
                          {item.state}
                        </span>
                      </td>
                      <td>{item.confidence}%</td>
                      <td>{item.raw_label}</td>
                      <td>{item.active_room || "—"}</td>
                      <td>{(item.active_mode || "raw").toUpperCase()}</td>
                      <td>
                        {item.updated_at ? new Date(item.updated_at).toLocaleTimeString() : "—"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      </main>
    </div>
  );
}
