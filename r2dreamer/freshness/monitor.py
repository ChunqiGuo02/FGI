from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class FrozenProbeStats:
    """Frozen calibration statistics used for online z-score computation."""

    mu: float
    sigma: float


class FreshnessMonitor:
    """Compute freshness score F(t) from z-score + EMA + weighted sum."""

    def __init__(
        self,
        weights: dict[str, float] | None = None,
        lambda_smooth: float = 0.95,
        tau_crisis: float = 3.0,
        eps: float = 1e-6,
        sigma_min: float = 1.0,
        crisis_mode: str = "f_ema",  # "any_z" (legacy) or "f_ema" (smoothed)
    ) -> None:
        weights = weights or {"nll": 1 / 3, "mae": 1 / 3, "kl": 1 / 3}
        norm = sum(weights.values())
        if norm <= 0:
            raise ValueError("weights must sum to a positive value")

        self.weights = {k: float(v / norm) for k, v in weights.items()}
        self.lambda_smooth = float(lambda_smooth)
        self.tau_crisis = float(tau_crisis)
        self.eps = float(eps)
        self.sigma_min = float(sigma_min)
        self.crisis_mode = crisis_mode

        self.frozen_stats: dict[str, FrozenProbeStats] = {}
        self._ema_f: float | None = None
        self._last_z: dict[str, float] = {}
        self._last_is_crisis: bool = False

    def calibrate(self, offline_probe_values: dict[str, list[float] | np.ndarray]) -> dict[str, dict[str, float]]:
        """Freeze mean/std per probe from offline data."""
        stats: dict[str, FrozenProbeStats] = {}
        for key, values in offline_probe_values.items():
            arr = np.asarray(values, dtype=np.float64)
            if arr.size == 0:
                raise ValueError(f"offline_probe_values[{key}] is empty")
            mu = float(arr.mean())
            sigma = float(arr.std(ddof=1)) if arr.size > 1 else 1.0
            # Fix 1: sigma floor prevents oversensitive z-scores when WM
            # fits offline data too well (low variance -> amplified z-scores
            # -> excessive crisis triggering -> scheduler stuck at H=1).
            stats[key] = FrozenProbeStats(mu=mu, sigma=max(sigma, self.sigma_min))
        self.frozen_stats = stats
        self._ema_f = None
        return {k: {"mu": v.mu, "sigma": v.sigma} for k, v in stats.items()}

    def _z_score(self, probes: dict[str, float]) -> dict[str, float]:
        if not self.frozen_stats:
            raise RuntimeError("FreshnessMonitor.calibrate must be called before update().")
        z: dict[str, float] = {}
        for key, value in probes.items():
            stats = self.frozen_stats[key]
            z[key] = float((value - stats.mu) / (stats.sigma + self.eps))
        return z

    def update(self, probes: dict[str, float]) -> float:
        z = self._z_score(probes)
        self._last_z = z

        f_raw = 0.0
        for key, weight in self.weights.items():
            f_raw += weight * z.get(key, 0.0)

        if self._ema_f is None:
            self._ema_f = float(f_raw)
        else:
            self._ema_f = float(self.lambda_smooth * self._ema_f + (1.0 - self.lambda_smooth) * f_raw)

        # Fix 2: Crisis detection uses EMA-smoothed F instead of individual
        # z-score spikes.  Single-probe transients no longer override the
        # scheduler; only sustained, aggregate signal elevation triggers
        # conservative fallback.
        if self.crisis_mode == "f_ema":
            self._last_is_crisis = self._ema_f > self.tau_crisis
        else:  # legacy: "any_z"
            self._last_is_crisis = any(v > self.tau_crisis for v in z.values())

        return self._ema_f

    def is_crisis(self) -> bool:
        return bool(self._last_is_crisis)

    @property
    def last_z_scores(self) -> dict[str, float]:
        return dict(self._last_z)
