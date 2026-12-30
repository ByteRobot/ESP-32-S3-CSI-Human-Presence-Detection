from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
import numpy as np


@dataclass
class IntelligenceConfig:
    breath_band: tuple[float, float] = (0.15, 0.8)
    motion_band: tuple[float, float] = (1.0, 6.0)
    sample_rate_hz: float = 10.0
    enter_occ_score: float = 0.58
    exit_occ_score: float = 0.36
    min_dwell_sec: float = 1.5


def sanitize_iq_frame(iq_nums: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Return (amplitudes, sanitized_phase) from interleaved I/Q integers."""
    if len(iq_nums) % 2 == 1:
        iq_nums = iq_nums[:-1]
    arr = np.asarray(iq_nums, dtype=np.float64).reshape(-1, 2)
    i_vals, q_vals = arr[:, 0], arr[:, 1]
    amps = np.hypot(i_vals, q_vals)

    phases = np.arctan2(q_vals, i_vals)
    unwrapped = np.unwrap(phases)
    idx = np.arange(len(unwrapped), dtype=np.float64)
    # Remove linear CFO/SFO slope across subcarriers
    slope = np.polyfit(idx, unwrapped, 1)[0] if len(unwrapped) > 2 else 0.0
    detrended = unwrapped - slope * idx
    detrended -= np.mean(detrended)
    return amps, detrended


def hampel_1d(x: np.ndarray, window: int = 5, n_sigmas: float = 3.0) -> np.ndarray:
    """Fast outlier removal for impulse CSI spikes."""
    out = x.copy()
    n = len(out)
    if n < window:
        return out
    half = window // 2
    k = 1.4826
    for i in range(half, n - half):
        seg = out[i - half : i + half + 1]
        med = np.median(seg)
        mad = k * np.median(np.abs(seg - med))
        if mad > 1e-9 and abs(out[i] - med) > n_sigmas * mad:
            out[i] = med
    return out


def extract_spectral_motion_features(
    amp_win: deque[np.ndarray],
    phase_win: deque[np.ndarray] | None = None,
    cfg: IntelligenceConfig = IntelligenceConfig(),
) -> dict[str, float]:
    """Extract physics-aware breathing vs walking/crossing descriptors."""
    amp_mat = np.vstack([hampel_1d(a) for a in amp_win])  # (T, S)
    t_len, n_sub = amp_mat.shape

    # Subcarrier spatial correlation (human motion breaks uniform fading)
    centered = amp_mat - np.mean(amp_mat, axis=0, keepdims=True)
    norms = np.linalg.norm(centered, axis=0, keepdims=True) + 1e-9
    corr = (centered.T @ centered) / (norms.T @ norms)
    off_diag = corr[~np.eye(n_sub, dtype=bool)]
    spatial_decorr = float(1.0 - np.mean(np.clip(off_diag, -1.0, 1.0)))

    # Temporal FFT across window for each subcarrier
    freqs = np.fft.rfftfreq(t_len, d=1.0 / max(cfg.sample_rate_hz, 0.5))
    spec = np.abs(np.fft.rfft(centered, axis=0)) ** 2
    total_e = float(np.sum(spec)) + 1e-9

    b_mask = (freqs >= cfg.breath_band[0]) & (freqs <= cfg.breath_band[1])
    m_mask = (freqs >= cfg.motion_band[0]) & (freqs <= cfg.motion_band[1])

    breath_e = float(np.sum(spec[b_mask])) / total_e if np.any(b_mask) else 0.0
    motion_e = float(np.sum(spec[m_mask])) / total_e if np.any(m_mask) else 0.0

    # First-difference kinetic energy (catches quick door_cross bursts)
    diffs = np.diff(amp_mat, axis=0) if t_len > 1 else np.zeros((1, n_sub))
    kinetic_energy = float(np.mean(diffs ** 2))

    feats = {
        "spec_breath_ratio": breath_e,
        "spec_motion_ratio": motion_e,
        "spec_motion_to_breath": (motion_e + 1e-6) / (breath_e + 1e-6),
        "spatial_decorr": spatial_decorr,
        "kinetic_energy": kinetic_energy,
        "amp_temporal_std": float(np.mean(np.std(amp_mat, axis=0))),
    }

    if phase_win and len(phase_win) == t_len:
        p_mat = np.vstack(phase_win)
        p_diff = np.diff(p_mat, axis=0) if t_len > 1 else np.zeros((1, n_sub))
        feats["phase_kinetic"] = float(np.mean(np.abs(p_diff)))
    else:
        feats["phase_kinetic"] = 0.0

    return feats


class AdaptivePresenceEngine:
    """Combines RF empty-prob, spectral motion score, Mahalanobis drift & dwell hysteresis."""

    def __init__(self, cfg: IntelligenceConfig = IntelligenceConfig()) -> None:
        self.cfg = cfg
        self.state = "UNKNOWN"
        self.last_switch_ts = 0.0
        self.empty_mean: np.ndarray | None = None
        self.empty_var: np.ndarray | None = None

    def fit_empty_baseline(self, empty_feats: np.ndarray) -> None:
        if empty_feats.ndim != 2 or len(empty_feats) < 5:
            return
        self.empty_mean = np.mean(empty_feats, axis=0)
        self.empty_var = np.var(empty_feats, axis=0) + 1e-4

    def anomaly_score(self, feat_vec: np.ndarray) -> float:
        if self.empty_mean is None or self.empty_var is None:
            return 0.0
        z2 = ((feat_vec - self.empty_mean) ** 2) / self.empty_var
        dist = math.sqrt(float(np.mean(z2)))
        return 1.0 - math.exp(-0.5 * (dist ** 2))

    def step(
        self,
        rf_empty_prob: float,
        adapter_empty_prob: float | None,
        spectral: dict[str, float],
        feat_vec: np.ndarray,
        now_ts: float,
    ) -> tuple[str, float, float]:
        base_occ = 1.0 - float(np.clip(rf_empty_prob, 0.0, 1.0))
        if adapter_empty_prob is not None:
            ad_occ = 1.0 - float(np.clip(adapter_empty_prob, 0.0, 1.0))
            occ_prob = 0.4 * base_occ + 0.6 * ad_occ
        else:
            occ_prob = base_occ

        motion_boost = min(0.35, 0.25 * spectral["spec_motion_ratio"] + 0.10 * spectral["spatial_decorr"])
        drift_score = self.anomaly_score(feat_vec)
        fused_occ = float(np.clip(0.70 * occ_prob + 0.20 * drift_score + motion_boost, 0.0, 1.0))

        if self.state == "UNKNOWN":
            self.state = "OCCUPIED" if fused_occ >= self.cfg.enter_occ_score else "EMPTY"
            self.last_switch_ts = now_ts
        elif (now_ts - self.last_switch_ts) >= self.cfg.min_dwell_sec:
            if self.state == "EMPTY" and fused_occ >= self.cfg.enter_occ_score:
                self.state = "OCCUPIED"
                self.last_switch_ts = now_ts
            elif self.state == "OCCUPIED" and fused_occ <= self.cfg.exit_occ_score:
                self.state = "EMPTY"
                self.last_switch_ts = now_ts

        conf = fused_occ if self.state == "OCCUPIED" else (1.0 - fused_occ)
        return self.state, round(conf * 100.0, 1), round((1.0 - fused_occ) * 100.0, 1)
