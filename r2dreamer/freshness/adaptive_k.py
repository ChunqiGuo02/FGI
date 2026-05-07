"""Adaptive replay ratio.

Lets the WM take extra gradient steps when freshness F is elevated, so
the model can catch up to a moving policy. When F is low, k stays at 0
to keep compute parity with the baseline. Implements the paper's
adaptive model:actor update ratio.
"""

import logging

logger = logging.getLogger(__name__)


class AdaptiveReplayRatio:
    """Pick extra WM-update count from the freshness score.

    The return value is the *extra* update count on top of the normal
    agent.update() call. A caller should run the normal step first, then
    call agent._train(...) extra_k more times.
    """

    def __init__(
        self,
        k_max: int = 5,
        f_threshold_low: float = 0.3,
        f_threshold_high: float = 1.0,
        crisis_k: int = 3,
        warmup_steps: int = 500,
    ):
        self.k_max = k_max
        self.f_threshold_low = f_threshold_low
        self.f_threshold_high = f_threshold_high
        self.crisis_k = crisis_k
        self.warmup_steps = warmup_steps

        self._step = 0
        self._total_extra_updates = 0

        logger.info(
            f"AdaptiveReplayRatio: k_max={k_max}, "
            f"thresholds=[{f_threshold_low}, {f_threshold_high}], "
            f"crisis_k={crisis_k}"
        )

    def get_extra_k(self, F: float, is_crisis: bool) -> int:
        """Return the extra update count for this step (0..k_max-1)."""
        self._step += 1

        if self._step < self.warmup_steps:
            return 0

        if is_crisis:
            extra = self.crisis_k
            self._total_extra_updates += extra
            return extra

        if F > self.f_threshold_high:
            extra = self.k_max - 1
        elif F > self.f_threshold_low:
            extra = 1
        else:
            extra = 0

        self._total_extra_updates += extra
        return extra

    @property
    def total_extra_updates(self) -> int:
        return self._total_extra_updates

    @property
    def overhead_ratio(self) -> float:
        if self._step == 0:
            return 0.0
        return self._total_extra_updates / self._step
