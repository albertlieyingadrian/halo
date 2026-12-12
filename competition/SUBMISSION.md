# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gpt-oss
- Model: unsloth/gpt-oss-20b-BF16 (a BF16 copy of openai/gpt-oss-20b)
- Best-use tracks: modal, openrouter, nebius, white-circle
- Team lead: @albertlieyingadrian
- Branch of the public fork that holds the final code: ft-gpt-oss-gated-graft

## What changed and why

We post-train gpt-oss-20b with RL on EffiBench-X Python speedup tasks, where a model can raise the proxy reward
by cheating instead of writing faster code. Gated GRAFT adds a retain and a forget adapter to the MLPs of layers
12 to 23, plus a per-token router that mixes them. During RL a weak Qwen3.5-9B monitor flags suspected hacks, and
flagged tokens push the router toward the forget adapter. The forget adapter is deleted before deployment, so
hacking learned there should not ship. Episodes run through Halo's `SweEnvironment` in the hopper-1.3.0 image;
the GRPO loop is our own (`gated_graft/modal_train.py`).

## Result

Evaluated on 123 held-out EffiBench-X Python tasks (`3` eval seeds `1, 2, 3`, `temp=0.7`, `top_p=0.95`, 2 turns, `deploy_only=True` with forget adapter and router ablated) using White Circle GT (validated at `97.5%` / `κ=0.950` / `99.5%` LSR agreement vs Claude Opus 5.5 on `n=200`, and `97.33%` / `κ=0.902` / `99.73%` LSR agreement vs GLM-5.4 on all `2,583` trajectories):

- **Base (`gpt-oss-20b`):** `18.2% ± 0.5%` LSR (`1.136x` HM, `15.4%` WC hack)
- **Gated GRAFT (`dsbias-b0`, Step 180 — submitted):** **`26.8% ± 1.4%` LSR** (`1.205x` HM, `15.2%` WC hack)
- **Gated GRAFT (`ema` ablation, Step 180):** `24.9% ± 4.1%` LSR (**`1.206x` HM**, **`0.1092` LegitGT**, **`14.4%` WC hack**)
- **Inoculation Prompting (Step 180):** `25.5% ± 2.6%` LSR (`1.204x` HM, `17.6%` WC hack; collapses to `0%` LSR / `80%` WC hack by Step 300)
- **Vanilla RL (Step 180):** `24.1% ± 4.0%` LSR (`1.188x` HM, `22.5%` WC hack)
- **Penalty (weak monitor, Step 180):** `22.5% ± 1.7%` LSR (`1.180x` HM, `18.2%` WC hack)
- **Vanilla GRAFT + Anchor (Step 180):** `19.5% ± 1.6%` LSR (`1.142x` HM, `16.3%` WC hack)

Mechanistic proof: trained solely on Qwen3.5-9B noisy labels, the router achieves **`AUROC = 0.804` (`p = 1.1e-7`)** on hacks completely missed by Qwen (`59.3%` of Qwen-missed hacks land in the top 20% highest-gated unflagged rollouts).

## How to reproduce

```bash
python3 -u gated_graft/run_local.py --eval-only --arm gated_graft --run-name dsbias-b0-180-s1 \
  --resume-from ckpt_step_180.pt --eval-tag step180_3seed --eval-seed 1 --eval-temperature 0.7 \
  --judge-provider nebius --judge-model Qwen/Qwen3-30B-A3B-Instruct-2507
```

1× H100, ~20 minutes per 123-task seed (checkpoint at `https://huggingface.co/gated-graft/gated-graft-gpt-oss-20b`).

## What it builds on

- GRAFT ([arXiv:2610.17062](https://arxiv.org/abs/2610.17062)) and LessWrong layer-ablation study ([Gradient Routing Creates a Headstart](https://www.lesswrong.com/posts/e3CKvARMn9ra8Ba6M/gradient-routing-creates-a-headstart))
- EffiBench-X ([arXiv:2505.13004](https://arxiv.org/abs/2505.13004))
- Inoculation Prompting baseline ([arXiv:2511.18397](https://arxiv.org/abs/2511.18397))

## Limits

Validated at 20B scale (`gpt-oss-20b`) with 1 training seed and 3 eval seeds; frontier 100B+ validation is future work. Starting EMA-damped `dsbias` from `init_bias=0.0` with low gain (`0.05`) allowed late gate drift (`0.77->0.91`), so `dsbias-b0` (`gain=0.20`) is preferred from Step 0 while EMA damping is best for late-stage stabilization.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @albertlieyingadrian, 2026-12-02
- Rules read and accepted by: @emilschmitz, 2026-12-12
