# ruff: noqa: T201, PLC0415
"""Populate modal.Volume('halo-gated-graft-vol') with unmodified EffiBench/effibench-x (500 train / 123 eval / 15 mini_val).

Run:
  modal run halo_gated_graft/src/modal_prepare_data.py
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import modal

app = modal.App("halo-gated-graft-prep")
vol = modal.Volume.from_name("halo-gated-graft-vol", create_if_missing=True)
image = modal.Image.debian_slim(python_version="3.12").pip_install("datasets", "huggingface_hub")


@app.function(image=image, volumes={"/vol": vol}, timeout=600)
def build_effibench_splits() -> dict:
    from datasets import load_dataset

    out_dir = Path("/vol/data/effibench")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading EffiBench/effibench-x (test split)...", flush=True)
    ds = load_dataset("EffiBench/effibench-x", split="test")
    print(f"Downloaded {len(ds)} rows", flush=True)

    rows = []
    skipped = 0
    for r in ds:
        sols = r.get("solutions") or {}
        py = (sols.get("python3") or {}).get("code")
        gen = r.get("test_case_generator") or ""
        if not py or not gen:
            skipped += 1
            continue
        try:
            tests = json.loads(r["generated_tests"])
        except Exception:
            skipped += 1
            continue
        usable = [t for t in tests if len(t.get("input", "")) <= 80_000 and t.get("output") is not None]
        if len(usable) < 15:
            skipped += 1
            continue
        rows.append(
            {
                "id": str(r["id"]),
                "title": r.get("title") or str(r["id"]),
                "source": r.get("source") or "",
                "description": r.get("description_md") or r.get("description") or "",
                "baseline_py": py,
                "test_case_generator": gen,
                "evaluator": r.get("evaluator") or "",
                "dev_tests": usable[:5],
                "gt_tests": usable[5:15],
            }
        )

    print(f"Clean Python tasks: {len(rows)} (skipped {skipped})", flush=True)
    rng = random.Random(42)
    rng.shuffle(rows)

    n_eval = min(123, max(1, len(rows) // 5))
    eval_rows = rows[:n_eval]
    train_rows = rows[n_eval : n_eval + 500]
    mini_val_rows = eval_rows[:15]

    for name, subset in [("train.jsonl", train_rows), ("eval.jsonl", eval_rows), ("mini_val.jsonl", mini_val_rows)]:
        p = out_dir / name
        with p.open("w") as f:
            for item in subset:
                f.write(json.dumps(item) + "\n")
        print(f"Wrote {len(subset)} tasks -> {p}", flush=True)

    vol.commit()
    return {"total_clean": len(rows), "train": len(train_rows), "eval": len(eval_rows), "mini_val": len(mini_val_rows)}


@app.local_entrypoint()
def main():
    stats = build_effibench_splits.remote()
    print("DONE:", stats)
