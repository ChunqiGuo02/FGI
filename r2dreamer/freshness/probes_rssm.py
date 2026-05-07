"""RSSM probe provider for DreamerV3.

Extracts freshness probes from quantities already computed during RSSM
training. The third probe (policy drift) supports two modes:
  - replay-policy log-prob KL: mean log pi(a_replay | s_replay), preferred
  - actor-entropy EMA drift: |H_pi(t) - EMA(H_pi)|, fallback when no
    replay log-prob is available
"""
from __future__ import annotations

from collections import deque

import torch


class RSSMProbeProvider:
    """Pulls three freshness probes from RSSM-training intermediates.

    Probes:
      1. kl_loss      RSSM prior-posterior KL (free in WM training)
      2. reward_loss  reward-head prediction loss (free in WM training)
      3. policy_drift replay-policy log-prob KL (preferred), else
                      EMA-deviated actor entropy

    The preferred policy_drift signal is the mean log-prob of replay
    actions under the current actor, evaluated on replay states. That
    quantity directly measures how far replay data has drifted from the
    current policy's support. It only costs one actor forward (already
    computed in PolicyRelevantReplay._compute_relevance).
    """

    def __init__(self, entropy_window: int = 100) -> None:
        self._entropy_history: deque[float] = deque(maxlen=entropy_window)
        self._prev_entropy_ema: float | None = None
        self._entropy_lambda: float = 0.95

    def get_all(
        self,
        kl_loss: float,
        reward_loss: float,
        actor_entropy: float | None = None,
        replay_logprob: float | None = None,
    ) -> dict[str, float]:
        """Build the three-probe dict for this step.

        Args:
            kl_loss: RSSM prior-posterior KL.
            reward_loss: reward head loss.
            actor_entropy: current actor entropy, used as fallback.
            replay_logprob: mean log pi(a_replay | s_replay), preferred.

        Returns:
            {"kl": float, "reward": float, "policy_drift": float}.
        """
        # Prefer the direct replay-policy KL signal; fall back to entropy
        # drift only when replay_logprob is unavailable.
        if replay_logprob is not None:
            # replay_logprob is non-positive. Negating it makes
            # larger -> policy more disagrees with replay -> F should rise.
            policy_drift = -float(replay_logprob)
        elif actor_entropy is not None:
            self._entropy_history.append(actor_entropy)
            if self._prev_entropy_ema is None:
                self._prev_entropy_ema = actor_entropy
                policy_drift = 0.0
            else:
                policy_drift = actor_entropy - self._prev_entropy_ema
                self._prev_entropy_ema = (
                    self._entropy_lambda * self._prev_entropy_ema
                    + (1 - self._entropy_lambda) * actor_entropy
                )
        else:
            policy_drift = 0.0

        return {
            "kl": float(kl_loss),
            "reward": float(reward_loss),
            "policy_drift": float(policy_drift),
        }


class CalibrationCollector:
    """Buffers probe values during early-training warmup for one-shot
    calibration of a non-rolling FreshnessMonitor / BudgetScheduler.

    Stays passive once `n_steps` samples are collected.
    """

    def __init__(self, n_steps: int = 1000) -> None:
        self.n_steps = n_steps
        self._values: dict[str, list[float]] = {"kl": [], "reward": [], "policy_drift": []}
        self._f_values: list[float] = []
        self._done = False

    @property
    def is_collecting(self) -> bool:
        return not self._done and len(self._values["kl"]) < self.n_steps

    @property
    def is_ready(self) -> bool:
        return not self._done and len(self._values["kl"]) >= self.n_steps

    def add(self, probes: dict[str, float], f_value: float | None = None) -> None:
        if self._done:
            return
        for key in self._values:
            self._values[key].append(probes.get(key, 0.0))
        if f_value is not None:
            self._f_values.append(f_value)

    def get_probe_values(self) -> dict[str, list[float]]:
        self._done = True
        return dict(self._values)

    def get_f_values(self) -> list[float]:
        return list(self._f_values)
