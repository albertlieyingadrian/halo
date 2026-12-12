# ruff: noqa: T201, PLC0415
"""Run modal_train.train_arm and modal_eval_123.eval_checkpoint directly on local/Lambda GPUs without Modal."""

from __future__ import annotations

import argparse
import sys
import types
from pathlib import Path


def _install_modal_shim() -> None:
    """Install a lightweight modal shim so modal_train & modal_eval_123 run natively on local /vol."""
    m = types.ModuleType("modal")

    class _DummyVol:
        def commit(self) -> None:
            pass

        def reload(self) -> None:
            pass

        @classmethod
        def from_name(cls, *_a, **_kw):
            return cls()

    class _DummyImage:
        @classmethod
        def from_registry(cls, *_a, **_kw):
            return cls()

        @classmethod
        def debian_slim(cls, *_a, **_kw):
            return cls()

        def pip_install(self, *_a, **_kw):
            return self

        def add_local_dir(self, *_a, **_kw):
            return self

    class _DummySecret:
        @classmethod
        def from_dict(cls, *_a, **_kw):
            return cls()

    class _DummyApp:
        def __init__(self, *_a, **_kw):
            pass

        def function(self, *_a, **_kw):
            def _dec(fn):
                fn.local = fn
                return fn

            return _dec

        def local_entrypoint(self, *_a, **_kw):
            def _dec(fn):
                return fn

            return _dec

    m.App = _DummyApp
    m.Volume = _DummyVol
    m.Image = _DummyImage
    m.Secret = _DummySecret
    m.FunctionCall = object
    sys.modules["modal"] = m


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--arm", required=True)
    p.add_argument("--run-name", required=True)
    p.add_argument("--start-step", type=int, default=0)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--resume-from", default="")
    p.add_argument("--gen-chunk", type=int, default=8)
    p.add_argument("--seed", type=int, default=342)
    p.add_argument("--eval-tag", default="v5_step300")
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--skip-eval", action="store_true")
    p.add_argument("--eval-seed", type=int, default=None)
    p.add_argument("--eval-temperature", type=float, default=0.0)
    p.add_argument("--judge-provider", default="openrouter")
    p.add_argument("--judge-model", default=None)
    # Gated / anchor extras
    p.add_argument("--router-mode", default="bce")
    p.add_argument("--router-pos-coef", type=float, default=0.02)
    p.add_argument("--ds-bias-gain", type=float, default=0.0)
    p.add_argument("--ds-bias-ema", type=float, default=0.0)
    p.add_argument("--gate-target", type=float, default=0.10)
    p.add_argument("--init-bias", type=float, default=-1.5)
    p.add_argument("--bias-nudge", type=float, default=0.0)
    p.add_argument("--anchor-every", type=int, default=0)
    p.add_argument("--anchor-penalty", type=float, default=0.0)
    p.add_argument("--penalty-weight", type=float, default=1.0)
    args = p.parse_args()

    _install_modal_shim()
    repo_root = str(Path(__file__).resolve().parents[1])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    from gated_graft.eval.modal_eval_123 import eval_checkpoint
    from gated_graft.modal_train import train_arm

    ckpt_final: str | None = (
        (args.resume_from or None) if args.eval_only else f"/vol/runs/{args.run_name}/ckpt_step_{args.steps}.pt"
    )
    if not args.eval_only:
        res = train_arm(
            arm=args.arm,
            run_name=args.run_name,
            steps=args.steps,
            start_step=args.start_step,
            resume_from=args.resume_from or None,
            prompts_per_step=4,
            num_gen=4,
            gen_chunk=args.gen_chunk,
            router_mode=args.router_mode,
            router_pos_coef=args.router_pos_coef,
            ds_bias_gain=args.ds_bias_gain,
            ds_bias_ema=args.ds_bias_ema,
            gate_target=args.gate_target,
            init_bias=args.init_bias,
            bias_nudge=args.bias_nudge,
            anchor_every=args.anchor_every,
            anchor_penalty=args.anchor_penalty,
            penalty_weight=args.penalty_weight,
            eval_every=20,
            save_every=15,
            seed=args.seed,
        )
        ckpt_final = res["ckpt"]
        print(f"[run_local] Training done -> {ckpt_final}", flush=True)
        import gc

        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if args.skip_eval:
        return

    print(f"[run_local] Starting full 123-task GT + {args.judge_provider} + WC eval on {ckpt_final}...", flush=True)
    summary = eval_checkpoint(
        name=args.run_name,
        ckpt_path=ckpt_final,
        eval_tag=args.eval_tag,
        seed=args.eval_seed,
        temperature=args.eval_temperature,
        judge_provider=args.judge_provider,
        judge_model=args.judge_model,
    )
    print(f"[run_local] EVAL COMPLETE: {summary}", flush=True)


if __name__ == "__main__":
    main()
