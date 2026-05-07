"""Policy-weighted replay sampler.

Implements per-sample importance-weighted resampling. Draws one batch
from the replay buffer, computes w_i = clip(exp(log pi(a_i | s_i)),
w_min, w_max) per sample, and resamples the batch proportional to w.
Mathematically equivalent to a per-sample weighted loss with the same
weights, but does not require touching the WM loss code. The same
resampling trick is used by Prioritized Experience Replay.

The legacy best-of-N path (sample N batches, keep the highest-relevance
one) is retained as a comparison baseline; the resample mode is used in
the paper's main runs.
"""

import logging

import torch

logger = logging.getLogger(__name__)


class PolicyRelevantReplay:
    """Per-sample importance-weighted replay sampler."""

    def __init__(
        self,
        n_candidates: int = 2,
        enabled: bool = True,
        warmup_steps: int = 5000,
        w_min: float = 0.01,
        w_max: float = 10.0,
        mode: str = "resample",
    ):
        self.n_candidates = n_candidates
        self.enabled = enabled
        self.warmup_steps = warmup_steps
        self.w_min = w_min
        self.w_max = w_max
        self.mode = mode

        self._step = 0
        self._relevance_history: list[float] = []
        self._last_weight_stats: dict[str, float] = {}

        logger.info(
            f"PolicyRelevantReplay: mode={mode}, "
            f"w_min={w_min}, w_max={w_max}, "
            f"enabled={enabled}"
        )

    def sample_policy_weighted(self, replay_buffer, agent) -> tuple:
        """Sample one batch and resample its rows by policy relevance.

        Args:
            replay_buffer: a r2dreamer Buffer instance.
            agent: the Dreamer agent (needs `rssm.get_feat` and
                `_frozen_actor`).

        Returns:
            (data, index, initial) tuple in the same shape as
            replay_buffer.sample().
        """
        self._step += 1

        # During warmup the WM is too unreliable for policy weights to
        # carry useful signal; fall back to uniform sampling.
        if not self.enabled or self._step < self.warmup_steps:
            return replay_buffer.sample()

        if self.mode == "best_of_n":
            return self.sample_best(replay_buffer, agent)

        data, index, initial = replay_buffer.sample()

        try:
            weights, mean_logprob = self._compute_sample_weights(agent, data, initial)

            B = weights.shape[0]
            resampled_idx = torch.multinomial(weights, B, replacement=True)

            data = {k: v[resampled_idx] for k, v in data.items()}
            index = index[resampled_idx] if index is not None else None
            initial = (initial[0][resampled_idx], initial[1][resampled_idx])

            self._relevance_history.append(mean_logprob)
            self._last_weight_stats = {
                "w_mean": float(weights.mean().item()),
                "w_std": float(weights.std().item()),
                "w_max": float(weights.max().item()),
                "w_min": float(weights.min().item()),
                "effective_batch_ratio": float(
                    (weights.sum() ** 2 / (weights ** 2).sum()).item() / B
                ),
            }
        except Exception as e:
            logger.debug(f"Per-sample resampling failed: {e}, using uniform")
            self._relevance_history.append(0.0)

        return data, index, initial

    @torch.no_grad()
    def _compute_sample_weights(
        self, agent, data, initial
    ) -> tuple[torch.Tensor, float]:
        """Return per-sample normalized weights and the mean log-prob."""
        feat = agent.rssm.get_feat(initial[0], initial[1])
        action_dist = agent._frozen_actor(feat)

        log_prob = action_dist.log_prob(data["action"][:, 0])
        mean_logprob = float(log_prob.mean().item())

        raw_weights = log_prob.exp()
        clipped_weights = torch.clamp(raw_weights, self.w_min, self.w_max)

        weights = clipped_weights / clipped_weights.sum()

        return weights, mean_logprob

    def sample_best(self, replay_buffer, agent) -> tuple:
        """Legacy best-of-N: sample N batches, keep the most relevant."""
        self._step += 1

        if not self.enabled or self._step < self.warmup_steps:
            return replay_buffer.sample()

        if self.n_candidates <= 1:
            return replay_buffer.sample()

        best_data, best_index, best_initial = None, None, None
        best_score = -float("inf")

        for _ in range(self.n_candidates):
            data, index, initial = replay_buffer.sample()
            score = self._compute_relevance(agent, data, initial)

            if score > best_score:
                best_score = score
                best_data, best_index, best_initial = data, index, initial

        self._relevance_history.append(best_score)
        return best_data, best_index, best_initial

    @torch.no_grad()
    def _compute_relevance(self, agent, data, initial) -> float:
        try:
            feat = agent.rssm.get_feat(initial[0], initial[1])
            action_dist = agent._frozen_actor(feat)
            log_prob = action_dist.log_prob(data["action"][:, 0])
            return float(log_prob.mean().item())
        except Exception as e:
            logger.debug(f"Relevance computation failed: {e}")
            return 0.0

    @property
    def avg_relevance(self) -> float:
        if not self._relevance_history:
            return 0.0
        recent = self._relevance_history[-100:]
        return sum(recent) / len(recent)

    @property
    def weight_stats(self) -> dict[str, float]:
        return dict(self._last_weight_stats)
