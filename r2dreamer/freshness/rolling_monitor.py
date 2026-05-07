"""Rolling freshness monitor with EMA-based calibration.

Computes a composite freshness score F_t from probe loss signals. Uses
running EMA of (mu, sigma) instead of a one-shot calibration phase so the
z-score reflects deviation from the recent trend rather than from an
early-training baseline (the WM is still random at calibration time).
"""
from __future__ import annotations

import math

import numpy as np


class RollingFreshnessMonitor:
    """Freshness monitor with EMA-based rolling calibration.

    Differs from a fixed-calibration monitor by:
    - no separate calibrate() phase; mu/sigma update from step 0
    - z-scores measure deviation from the recent trend, not from init
    - works in online training where probe losses keep decreasing

    Signal convention:
    - F > 0  loss above recent average (WM degrading), shorten H
    - F ~ 0  loss steady, keep H
    - F < 0  loss below recent average (WM improving), allow longer H
    """

    def __init__(
        self,
        weights: dict[str, float] | None = None,
        alpha: float = 0.01,
        lambda_smooth: float = 0.995,
        tau_crisis: float = 3.0,
        eps: float = 1e-6,
        warmup_steps: int = 100,
    ) -> None:
        weights = weights or {"kl": 0.4, "reward": 0.3, "policy_drift": 0.3}
        norm = sum(weights.values())
        self.weights = {k: float(v / norm) for k, v in weights.items()}
        self.alpha = float(alpha)
        self.lambda_smooth = float(lambda_smooth)
        self.tau_crisis = float(tau_crisis)
        self.eps = float(eps)
        self.warmup_steps = int(warmup_steps)

        self._running_mu: dict[str, float] = {}
        self._running_var: dict[str, float] = {}
        self._step_count: dict[str, int] = {}

        self._ema_f: float | None = None
        self._last_z: dict[str, float] = {}
        self._last_is_crisis: bool = False

    def update(self, probes: dict[str, float]) -> float:
        """Push new probe values, return the EMA-smoothed F."""
        z: dict[str, float] = {}

        for key, val in probes.items():
            val = float(val)
            if key not in self._running_mu:
                self._running_mu[key] = val
                self._running_var[key] = 1.0
                self._step_count[key] = 1
                z[key] = 0.0
            else:
                self._step_count[key] += 1
                n = self._step_count[key]

                if n < self.warmup_steps:
                    effective_alpha = max(self.alpha, 1.0 / n)
                else:
                    effective_alpha = self.alpha

                old_mu = self._running_mu[key]
                self._running_mu[key] = (1 - effective_alpha) * old_mu + effective_alpha * val

                diff = val - self._running_mu[key]
                self._running_var[key] = (
                    (1 - effective_alpha) * self._running_var[key]
                    + effective_alpha * diff * diff
                )

                sigma = math.sqrt(self._running_var[key]) + self.eps
                z[key] = (val - self._running_mu[key]) / sigma

        self._last_z = z

        f_raw = sum(self.weights.get(k, 0.0) * z.get(k, 0.0) for k in self.weights)

        if self._ema_f is None:
            self._ema_f = float(f_raw)
        else:
            self._ema_f = float(
                self.lambda_smooth * self._ema_f + (1 - self.lambda_smooth) * f_raw
            )

        self._last_is_crisis = self._ema_f > self.tau_crisis

        return self._ema_f

    def is_crisis(self) -> bool:
        return bool(self._last_is_crisis)

    @property
    def last_z_scores(self) -> dict[str, float]:
        return dict(self._last_z)

    @property
    def is_warmed_up(self) -> bool:
        if not self._step_count:
            return False
        return all(n >= self.warmup_steps for n in self._step_count.values())
