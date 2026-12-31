<div align="center">

# OptLoop

### Skip steps or cut loops?

**Latency-aware allocation for looped diffusion transformers**

[![Paper](https://img.shields.io/badge/arXiv-2612.28420-b31b1b.svg)](https://arxiv.org/abs/2612.28420)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-2ea44f.svg)](LICENSE)

[Paper](https://arxiv.org/abs/2612.28420) · [PDF](https://arxiv.org/pdf/2612.28420) · [Code](https://github.com/Rivflyyy/OptLoop)

</div>

> **Paper link status**
>
> The arXiv link currently points to the interim record [arXiv:2612.28420](https://arxiv.org/abs/2612.28420). It will be updated to the latest manuscript when the paper is uploaded again.

**Jin Li**<sup>1,\*</sup>, **Yueye Yang**<sup>2</sup>, **Tao Chen**<sup>3</sup>, **Saikun Sun**<sup>2</sup>, **Chenhui Wu**<sup>1,&dagger;</sup>

<sup>1</sup>Renxing Intelligence &nbsp;·&nbsp; <sup>2</sup>Hangzhou Dianzi University &nbsp;·&nbsp; <sup>3</sup>Olympus Hedge Fund Investment Co., Ltd.  
<sup>\*</sup>Corresponding author: `jinli@hdu.edu.cn` &nbsp;·&nbsp; <sup>&dagger;</sup>Project leader: `elbert@renxing.co`

---

## Overview

Looped diffusion transformers reuse a shared group of transformer blocks repeatedly inside each denoising step, surrounded by fixed preamble and decoding blocks. At inference time, compute can be reduced along two coupled axes:

- **Step skipping ($a_i = 0$)**: skip the denoiser and reuse the cached guided velocity from the last active step (zero denoiser latency).
- **Loop truncation ($a_i = k \in \mathcal{K}_{\mathrm{train}}$)**: run $k < K_{\max}$ shared-block iterations at an active step while still paying the fixed surrounding blocks ($c_{\mathrm{fix}}$).

**OptLoop** is a training-free offline scheduler that measures per-step hardware latencies $c(k)$ together with active-truncation errors $\hat{e}_i^{\mathrm{act}}(k)$ and Markov velocity-reuse errors $\hat{e}_i^{\mathrm{cache}}(\Delta, k_{\mathrm{last}})$ on a small set of unlabeled prompts, then solves an exact latency-budgeted Markov dynamic program over $\mathcal{A} = \{0\} \cup \mathcal{K}_{\mathrm{train}}$ in under a second on CPU. At inference time, the resulting static schedule runs as an $O(1)$ lookup table with zero online probing.

This repository contains the standalone, clean core implementation of **OptLoop** (exact Markov DP solver, profiling & hardware latency benchmarking utilities, static scheduled Euler sampler, adapters for Looped-DiT, Surjo-Image, and SDXSv3, and archived calibration profiles).

### Pipeline

<p align="center">
  <img src="assets/figures/optloop_pipeline.png" alt="OptLoop paper pipeline figure" width="100%">
</p>

The figure above is the main pipeline figure from the paper. It shows offline profiling, exact budgeted allocation, and static-schedule inference in one view.

## Pareto frontier

OptLoop traces the quality–latency frontier across step skipping, loop truncation, and hybrid schedules. The plot below is the paper's Pareto comparison on Looped-DiT B/16.

<p align="center">
  <img src="assets/figures/optloop_pareto_frontier.png" alt="OptLoop Pareto frontier comparing quality and latency" width="100%">
</p>

## Repository Layout

```text
optloop/
├── dp.py                   # Exact Markov DP solver, budget frontier sweep, c_fix fit, weights
├── profile.py              # OptLoopProfile schema + generic single-pass / multi-pass profiling
├── sampler.py              # OptLoopSchedule schema + static O(1) scheduled Euler sampler
└── backbones/
    ├── looped_dit.py       # Looped-DiT B/16 adapter (single-pass intermediate-exit profiling)
    ├── surjo.py            # Surjo-Image adapter (multi-pass per-depth profiling)
    └── sdxsv3.py           # SDXSv3 adapter (multi-pass per-depth profiling, native flow grid)
profiles/
├── looped_dit_b16_t100_r35.json  # Calibrated profile (T=100, K_max=4, R_max=35, c_fix=0.394)
├── surjo_image_t50_r15.json      # Calibrated profile (T=50,  K_max=2, R_max=15, c_fix=0.638)
├── sdxsv3_t28_r10.json           # Calibrated profile (T=28,  K_max=2, R_max=10, c_fix=0.175)
└── schedules.json                # Pre-solved paper schedules for all three backbones
scripts/
├── solve_schedule.py       # CPU CLI: solve exact Markov DP from any profile and budget
├── analyze_regimes.py      # CPU CLI: operating-regime and discrete-slack audit
└── run_backbone.py         # GPU CLI: profile and generate images on supported backbones
tests/                      # Unit tests (DP exactness, archived schedule reproduction, mock PyTorch)
```

## Installation

The exact Markov DP solver, profile utilities, and regime analysis require only **NumPy**:

```bash
pip install -e .
```

For GPU profiling and backbone inference:

```bash
pip install -e ".[backbones]"
```

## Quick Start (CPU Only)

### 1. Solve a Schedule from an Archived Profile

Solve OptLoop's exact Markov DP on CPU in `< 0.25 s` using any included profile:

```bash
# Looped-DiT B/16 at 15% latency cap (whole-step cap -> converges to pure full-depth skipping)
python scripts/solve_schedule.py \
  --profile profiles/looped_dit_b16_t100_r35.json \
  --latency-pct 15 \
  --out outputs/looped_dit_15pct.json

# Looped-DiT B/16 at 6% latency cap (ultra-low budget -> activates mixed loop depths {0, 1, 2, 4})
python scripts/solve_schedule.py \
  --profile profiles/looped_dit_b16_t100_r35.json \
  --latency-pct 6

# Surjo-Image at 25% latency cap (mixed depth: 10 full + 3 shallow steps)
python scripts/solve_schedule.py \
  --profile profiles/surjo_image_t50_r15.json \
  --latency-pct 25

# Special cases: step-only DP ({0, K_max}) or loop-only DP ({1..K_max})
python scripts/solve_schedule.py \
  --profile profiles/looped_dit_b16_t100_r35.json \
  --latency-pct 6 \
  --mode step-only
```

### 2. Reproduce the Operating-Regime & Discrete-Slack Analysis

Verify on CPU that all 41 whole-step caps in `10%–50%` on Looped-DiT B/16 match step-only DP, while 741 of 4,001 integer caps (e.g., `B = 1054`, `B = 1570`) strictly benefit from shallow updates due to discrete cost slack:

```bash
python scripts/analyze_regimes.py --profile profiles/looped_dit_b16_t100_r35.json
```

### 3. Python API

```python
from optloop import OptLoopProfile, solve_joint_markov_dp

profile = OptLoopProfile.load("profiles/looped_dit_b16_t100_r35.json")
result = solve_joint_markov_dp(
    e_act=profile.e_act,
    e_cache=profile.e_cache,
    step_costs=profile.int_costs,
    budget=profile.budget_from_fraction(0.15),
    allowed_actions=[0, 1, 2, 3, 4],
    max_run=profile.max_run,
)
print(result.action_counts)   # {0: 85, 1: 0, 2: 0, 3: 0, 4: 15}
print(result.schedule[:10])   # static O(1) schedule a*[0..T-1]
```

To plug OptLoop into any custom PyTorch looped denoiser, use `measure_step_latencies` and `profile_velocity_tables` in `optloop/profile.py` together with `euler_sample_with_schedule` in `optloop/sampler.py`.

## GPU Profiling & Scheduled Inference

Each backbone adapter connects directly to its respective upstream model weights without bundling third-party checkpoints:

```bash
# Profile Looped-DiT B/16 (single-pass intermediate-exit profiling)
python scripts/run_backbone.py profile \
  --backbone looped_dit \
  --repo-dir /path/to/looped-dit \
  --checkpoint /path/to/looped-dit-b16.pt \
  --text-encoder /path/to/flan-t5-large \
  --prompts-file calibration_prompts.txt \
  --out outputs/my_profile.json

# Generate images using an archived profile and target latency budget
python scripts/run_backbone.py generate \
  --backbone looped_dit \
  --repo-dir /path/to/looped-dit \
  --checkpoint /path/to/looped-dit-b16.pt \
  --text-encoder /path/to/flan-t5-large \
  --profile profiles/looped_dit_b16_t100_r35.json \
  --latency-pct 15 \
  --prompt "a photo of a brown bear" \
  --out-dir outputs/images
```

Surjo-Image (`--backbone surjo`) and SDXSv3 (`--backbone sdxsv3`) are supported through the same CLI (`scripts/run_backbone.py`).

## Included Profiles & Pre-Solved Schedules

All pre-solved schedules in `profiles/schedules.json` are reproduced directly from the included calibration profiles:

| Backbone | $T$ | $K_{\max}$ | $R_{\max}$ | $c_{\mathrm{fix}}$ | Integer Costs `[c(0)..c(K)]` | Example Mixed-Depth Regime |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Looped-DiT B/16 | 100 | 4 | 35 | `0.394` | `[0, 54, 70, 85, 100]` | 6% cap: `{0: 93, 1: 1, 2: 2, 4: 4}` |
| Surjo-Image | 50 | 2 | 15 | `0.638` | `[0, 82, 100]` | 25% cap: `{0: 37, 1: 3, 2: 10}` |
| SDXSv3 | 28 | 2 | 10 | `0.175` | `[0, 59, 100]` | 35% cap: `{0: 18, 1: 1, 2: 9}` |

## Testing

Run the full CPU unit test suite (verifies DP optimality against brute force, exact reproduction of all archived schedules, discrete-slack boundaries, and mock PyTorch profiling/sampling):

```bash
python -m unittest discover -s tests -v
```

## Citation

```bibtex
@article{li2026optloop,
  title={OptLoop: Skip Steps or Cut Loops? Latency-Aware Allocation for Looped Diffusion Transformers},
  author={Li, Jin and Yang, Yueye and Chen, Tao and Sun, Saikun and Wu, Chenhui},
  year={2026}
}
```

## License

This project is released under the [MIT License](LICENSE).
