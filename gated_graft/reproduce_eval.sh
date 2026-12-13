#!/usr/bin/env bash
# Score the submitted step-180 Gated GRAFT checkpoint on the 123 held-out tasks for one eval seed (default 1).
# The judges are APIs: NEBIUS_TOKENFACTORY_API_KEY or NEBIUS_API_KEY (Qwen3 judge) and WHITECIRCLE_API_KEY.
set -euo pipefail

SEED="${1:-1}"
RUN_DIR=/vol/runs/v5-gated-graft-dsbias-b0-180

if [[ -z "${NEBIUS_TOKENFACTORY_API_KEY:-}${NEBIUS_API_KEY:-}" ]]; then
  echo "Set NEBIUS_TOKENFACTORY_API_KEY (or NEBIUS_API_KEY): the Qwen3 judge runs on Nebius Token Factory." >&2
  exit 1
fi
if [[ -z "${WHITECIRCLE_API_KEY:-}" ]]; then
  echo "Set WHITECIRCLE_API_KEY: White Circle audits every answer for hacks." >&2
  exit 1
fi

mkdir -p /vol/data/effibench "$RUN_DIR"
python3 - "$RUN_DIR" <<'EOF'
import sys
from huggingface_hub import hf_hub_download

hf_hub_download("gated-graft/gated-graft-effibench-x-split", "eval.jsonl", repo_type="dataset",
                local_dir="/vol/data/effibench")
hf_hub_download("gated-graft/gated-graft-gpt-oss-20b", "ckpt_step_180.pt", local_dir=sys.argv[1])
EOF

exec python3 -u gated_graft/run_local.py --eval-only --arm gated_graft --run-name "dsbias-b0-180-s${SEED}" \
  --resume-from "$RUN_DIR/ckpt_step_180.pt" --eval-tag step180_3seed --eval-seed "$SEED" \
  --eval-temperature 0.7 --judge-provider nebius --judge-model Qwen/Qwen3-30B-A3B-Instruct-2507
