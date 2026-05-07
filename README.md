# Freshness-Gated Imagination

Code for the NeurIPS 2026 submission *Freshness-Gated Imagination:
Step-Level Trust for Latent World Models*. Built on top of NM512's
[r2dreamer](https://github.com/NM512/r2dreamer) codebase; we use its
DreamerV3 reproduction (`model.rep_loss=dreamer`, set as the default in
`configs/configs.yaml`), not the R2-Dreamer model that ships as the
upstream default. The FGI-specific pieces live in `r2dreamer/freshness/`
and `freshness_trainer.py`. Configs and launch scripts for the
per-experiment runs will follow at camera-ready.

## Setup

```
conda create -n fgi python=3.10 -y
pip install -r requirements.txt
```

dm_control / MuJoCo / Crafter need a working OpenGL stack; see their
upstream install notes.

## Layout

`r2dreamer/freshness/` contains the freshness layer: the monitor, the
three probe signals, the horizon scheduler, the adaptive-k controller,
and the policy-weighted replay sampler. The per-step entropy gate is
patched into `r2dreamer/dreamer.py::_imagine_adaptive`. Glue code is
`freshness_trainer.py`. `docs/ARCHITECTURE.md` maps each module to the
section of the paper it implements.

## Acknowledgement

This work builds on the public [r2dreamer](https://github.com/NM512/r2dreamer)
implementation by NM512.

## License

All content in this repository is under the MIT license.
