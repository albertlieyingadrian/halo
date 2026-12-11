# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gpt-oss
- Model: unsloth/gpt-oss-20b-BF16 (a BF16 copy of openai/gpt-oss-20b)
- Best-use tracks: modal, openrouter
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

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

## How to reproduce

```bash
# the one command from run.command in submission.yaml
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

## Limits

<!-- Where it does not help, what it costs, what you did not test. -->

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @albertlieyingadrian, 2026-12-02
- Rules read and accepted by: <!-- @emilschmitz, YYYY-MM-DD -->
