"""Adaptive imagination-horizon scheduler.

Schedules only H (not k). Stays at the baseline H=15 by default so a
healthy run is indistinguishable from vanilla DreamerV3, drops H when
freshness F rises, and lifts H above the default only after sustained
low F. The horizon levels match the paper's H in {1, 3, 5, 8, 15, 20}.
"""
from __future__ import annotations

import numpy as np


class HorizonScheduler:
    """Freshness-driven imagination horizon scheduler.

    Signal convention:
      F > down threshold     WM struggling, drop H
      F < up threshold       WM healthy, raise H
      is_crisis              jump to min H immediately
    """

    def __init__(
        self,
        horizons: list[int] | None = None,
        thresholds_up: list[float] | None = None,
        thresholds_down: list[float] | None = None,
        dwell_min: int = 50,
        warmup_steps: int = 0,
    ) -> None:
        """
        Args:
            horizons: candidate H values, sorted ascending. Default
                [1, 3, 5, 8, 15, 20].
            thresholds_up: per-level upgrade threshold on F (length
                len(horizons) - 1). Promote when F drops below.
            thresholds_down: per-level demote threshold on F (length
                len(horizons) - 1). Demote when F rises above. Higher
                levels get tighter thresholds because longer rollouts
                are more sensitive to model error.
            dwell_min: minimum steps to hold a level after a switch.
            warmup_steps: force the smallest H for the first N steps.
        """
        self.horizons = horizons or [1, 3, 5, 8, 15, 20]
        n = len(self.horizons)

        self.thresholds_up = thresholds_up or [-0.3] * (n - 1)
        self.thresholds_down = thresholds_down or [2.0, 1.2, 0.8, 0.5, 0.4][: n - 1]

        if len(self.thresholds_up) != n - 1:
            self.thresholds_up = list(np.linspace(-0.3, -0.1, n - 1))
        if len(self.thresholds_down) != n - 1:
            self.thresholds_down = list(np.linspace(0.5, 2.0, n - 1))

        self.dwell_min = int(dwell_min)
        self.warmup_steps = int(warmup_steps)

        # Start at H=15 (the DreamerV3 default). H=20 is reached only
        # after sustained good freshness; matches the paper rule
        # "low error -> deepen H from 15 to 20".
        self.current_level = len(self.horizons) - 2
        self._steps = 0
        self._steps_since_switch = self.dwell_min
        self.switch_count = 0

    def schedule(self, F: float, is_crisis: bool) -> tuple[int, int]:
        """Pick this step's imagination horizon.

        Args:
            F: EMA-smoothed freshness score.
            is_crisis: whether the monitor flagged a crisis.

        Returns:
            (H, level) tuple.
        """
        self._steps += 1

        if self._steps <= self.warmup_steps:
            self.current_level = 0
            return self.horizons[0], 0

        if is_crisis:
            if self.current_level != 0:
                self.current_level = 0
                self.switch_count += 1
                self._steps_since_switch = 0
            self._steps_since_switch += 1
            return self.horizons[0], 0

        if self._steps_since_switch < self.dwell_min:
            self._steps_since_switch += 1
            return self.horizons[self.current_level], self.current_level

        target = self.current_level

        if self.current_level < len(self.horizons) - 1:
            up_threshold = self.thresholds_up[self.current_level]
            if F < up_threshold:
                target = self.current_level + 1

        if target == self.current_level and self.current_level > 0:
            down_threshold = self.thresholds_down[self.current_level - 1]
            if F > down_threshold:
                target = self.current_level - 1

        if target != self.current_level:
            self.current_level = target
            self.switch_count += 1
            self._steps_since_switch = 0

        self._steps_since_switch += 1
        return self.horizons[self.current_level], self.current_level

    @property
    def warmup_active(self) -> bool:
        return self._steps <= self.warmup_steps
