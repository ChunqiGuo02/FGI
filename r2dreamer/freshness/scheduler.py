from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BucketPair:
    """One equal-compute bucket pair."""

    H: int
    k: int


class BudgetScheduler:
    """Freshness-driven scheduler with warmup, crisis override, hysteresis, dwell."""

    def __init__(
        self,
        buckets_H: list[int] | None = None,
        k_values: list[int] | None = None,
        dwell_min: int = 50,
        warmup_min: int = 200,
        warmup_stable: int = 100,
        percentiles_enter: list[float] | None = None,
        percentiles_exit: list[float] | None = None,
    ) -> None:
        buckets_H = buckets_H or [1, 3, 5, 8, 15]
        k_values = k_values or [10, 4, 3, 2, 1]
        if len(buckets_H) != len(k_values):
            raise ValueError("buckets_H and k_values must have same length")

        self.bucket_pairs = [BucketPair(H=int(h), k=int(k)) for h, k in zip(buckets_H, k_values)]
        self.dwell_min = int(dwell_min)
        self.warmup_min = int(warmup_min)
        self.warmup_stable = int(warmup_stable)

        self.percentiles_enter = percentiles_enter or [50, 75, 90, 99]
        self.percentiles_exit = percentiles_exit or [45, 70, 85, 95]
        if len(self.percentiles_enter) != len(self.bucket_pairs) - 1:
            raise ValueError("percentiles_enter length must be n_buckets-1")
        if len(self.percentiles_exit) != len(self.bucket_pairs) - 1:
            raise ValueError("percentiles_exit length must be n_buckets-1")

        self.tau_enter: list[float] = []
        self.tau_exit: list[float] = []
        self.current_bucket = len(self.bucket_pairs) - 1
        self._steps_since_switch = self.dwell_min
        self._steps = 0
        self._warmup_steps = 0
        self._warmup_stable_steps = 0
        self.switch_count = 0

    def calibrate(self, F_offline_dist: list[float] | np.ndarray) -> dict[str, list[float]]:
        arr = np.asarray(F_offline_dist, dtype=np.float64)
        if arr.size == 0:
            raise ValueError("F_offline_dist is empty")
        self.tau_enter = [float(x) for x in np.percentile(arr, self.percentiles_enter)]
        self.tau_exit = [float(x) for x in np.percentile(arr, self.percentiles_exit)]
        return {"tau_enter": list(self.tau_enter), "tau_exit": list(self.tau_exit)}

    def _switch(self, new_bucket: int) -> None:
        new_bucket = int(np.clip(new_bucket, 0, len(self.bucket_pairs) - 1))
        if new_bucket != self.current_bucket:
            self.current_bucket = new_bucket
            self.switch_count += 1
            self._steps_since_switch = 0

    def schedule(self, F: float, is_crisis: bool) -> tuple[int, int, int]:
        if not self.tau_enter or not self.tau_exit:
            raise RuntimeError("BudgetScheduler.calibrate must be called before schedule().")

        self._steps += 1

        # Warmup: force conservative pair for at least warmup_min steps.
        if self._warmup_steps < self.warmup_min:
            self._warmup_steps += 1
            forced = self.bucket_pairs[0]
            self.current_bucket = 0
            return forced.H, forced.k, 0

        # Crisis gate: immediate fallback to most conservative bucket.
        if is_crisis:
            self._switch(0)
            p = self.bucket_pairs[self.current_bucket]
            self._steps_since_switch += 1
            return p.H, p.k, self.current_bucket

        # Dwell constraint.
        if self._steps_since_switch < self.dwell_min:
            self._steps_since_switch += 1
            p = self.bucket_pairs[self.current_bucket]
            return p.H, p.k, self.current_bucket

        target = self.current_bucket

        # Enter higher risk region: move to more conservative bucket.
        if self.current_bucket > 0:
            enter_idx = (len(self.bucket_pairs) - 1) - self.current_bucket
            if F >= self.tau_enter[enter_idx]:
                target = self.current_bucket - 1

        # Exit to more aggressive bucket if sufficiently stable.
        if target == self.current_bucket and self.current_bucket < len(self.bucket_pairs) - 1:
            exit_idx = (len(self.bucket_pairs) - 2) - self.current_bucket
            if F < self.tau_exit[exit_idx]:
                target = self.current_bucket + 1

        self._switch(target)
        self._steps_since_switch += 1
        p = self.bucket_pairs[self.current_bucket]
        return p.H, p.k, self.current_bucket

    @property
    def warmup_active(self) -> bool:
        return self._warmup_steps < self.warmup_min
