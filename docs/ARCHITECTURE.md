# Architecture

A short tour of the code, intended for reviewers checking that the
implementation matches the algorithm described in the paper.

## How FGI plugs into DreamerV3

DreamerV3 trains an actor-critic on imagined latent rollouts produced
by an RSSM world model. Each training iteration:

1. Sample a batch of real trajectories from the replay buffer.
2. Update the world model on those trajectories.
3. From the posterior states at every batch step, imagine forward by
   a fixed horizon H using the RSSM prior.
4. Compute a lambda-return along each imagined trajectory and
   back-propagate to the actor and value heads.

FGI inserts a thin trust layer at two points in this loop.

**Per-step gate (inside step 3).** At each imagined step t, the RSSM
prior emits a categorical distribution over latent codes. We take its
entropy `H_t` and map it through a soft sigmoid gate `g_t`. The gate
multiplies the per-step return contribution *after* the standard
discount-continuation product, so suppressing one step does not zero
out the steps after it (this is the "cascading truncation" issue
discussed in the paper). The patched imagination is in
`r2dreamer/dreamer.py::_imagine_adaptive`.

**Macro controller (between steps 1 and 2).** A rolling monitor
maintains an exponential moving average of three signals: posterior
KL, reward prediction error, and a policy-drift proxy. The aggregated
freshness score `F_t` feeds three downstream knobs: the imagination
horizon H, an extra world-model update count k, and a per-sample
weight on the replay sampler. The monitor and the three knobs are
implemented in `r2dreamer/freshness/`.

## File map

The freshness layer is the only new code. Everything else is the
upstream NM512 DreamerV3 PyTorch port with small probe hooks added.

    r2dreamer/freshness/
      rolling_monitor.py    F_t computation: EMA, z-score, crisis flag
      probes_rssm.py        the three probe signals (KL, reward, drift)
      horizon_scheduler.py  picks H from a discrete ladder based on F_t
      adaptive_k.py         picks the extra WM update count k
      policy_replay.py      policy-weighted replay candidate selection
      scheduler.py          legacy bucket-based macro scheduler
                            (BudgetScheduler); superseded by
                            horizon_scheduler.py + adaptive_k.py
      monitor.py            legacy F_t monitor (FreshnessMonitor);
                            superseded by rolling_monitor.py
      __init__.py

    r2dreamer/dreamer.py
      _imagine_adaptive     the imagine loop with the per-step gate
      _train_with_freshness Dreamer training step that consults the
                            macro controller

    r2dreamer/rssm.py       a small `entropy_per_step()` helper on the
                            prior; otherwise unchanged

    freshness_trainer.py    integration entry point: instantiates the
                            rolling monitor and the three macro knobs,
                            and registers their callbacks with the
                            standard Dreamer trainer

The Hydra configs under `r2dreamer/configs/` carry only the upstream
DreamerV3 settings. The `freshness:` block is intentionally redacted in
this release; the defaults visible in each module's `__init__`
signature are a self-consistent debug configuration but **do not**
match the values used in the paper experiments.

## Mapping to the paper

| Paper section / object | Code location |
|---|---|
| Per-step gate g_t (Sec 3.2, Eq. for soft gate) | `dreamer.py::_imagine_adaptive` |
| Freshness signal F_t (Sec 3.1, EMA-aggregated) | `freshness/rolling_monitor.py` |
| Adaptive horizon H (Sec 3.3) | `freshness/horizon_scheduler.py` |
| Extra WM update count k (Sec 3.3) | `freshness/adaptive_k.py` |
| Policy-relevant replay (Sec 3.3) | `freshness/policy_replay.py` |
| Algorithm 1 (training loop) | `freshness_trainer.py` |
| Probes (KL, reward MSE, policy drift) | `freshness/probes_rssm.py` |
