import argparse
import json
import os
import subprocess
import sys

import matplotlib.pyplot as plt
import numpy as np


DEFAULT_LRS = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
SWEEP_ITERS = 2000
EVAL_INTERVAL = 200
EVAL_ITERS = 30


def run_sweep_for_lr(lr: float, data_dir: str, out_dir: str, micro_batch: int,
                     seq_len: int, device: str, dtype: str) -> float:
    lr_tag = f"lr_{lr:.0e}".replace("-", "n")
    run_dir = os.path.join(out_dir, lr_tag)
    os.makedirs(run_dir, exist_ok=True)

    cmd = [
        sys.executable, "train.py",
        "--config", "configs/tiny.json",
        "--data_dir", data_dir,
        "--out_dir", run_dir,
        "--lr", str(lr),
        "--micro_batch", str(micro_batch),
        "--seq_len", str(seq_len),
        "--eval_interval", str(EVAL_INTERVAL),
        "--eval_iters", str(EVAL_ITERS),
        "--warmup_iters", "50",
        "--device", device,
        "--dtype", dtype,
    ]

    stats_path = os.path.join(data_dir, "split_stats.json")
    if os.path.exists(stats_path):
        with open(stats_path) as f:
            sp = json.load(f)
        train_tokens = sp["n_tokens"]["train"]
        batch_size_tokens = max(micro_batch * seq_len, train_tokens // SWEEP_ITERS)
        unit = micro_batch * seq_len
        batch_size_tokens = max(unit, (batch_size_tokens // unit) * unit)
    else:
        batch_size_tokens = 131072

    cmd += ["--batch_size_tokens", str(batch_size_tokens), "--epochs", "1"]

    print(f"\n{'─'*60}")
    print(f"  LR = {lr:.1e}  →  {run_dir}")
    print(f"{'─'*60}")

    result = subprocess.run(cmd, capture_output=False, text=True)
    if result.returncode != 0:
        print(f"  Training FAILED for lr={lr:.1e}")
        return float("inf")

    stats_file = os.path.join(run_dir, "train_stats.json")
    if not os.path.exists(stats_file):
        return float("inf")

    with open(stats_file) as f:
        stats = json.load(f)

    val_losses = stats.get("val_losses", [])
    if not val_losses:
        return float("inf")

    return val_losses[-1]["val_loss"]


def plot_sweep(lrs: list, val_losses: list, out_dir: str, best_lr: float):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(lrs, val_losses, "o-", color="steelblue", linewidth=2, markersize=8)
    ax.axvline(best_lr, color="red", linestyle="--", linewidth=1.5, label=f"Best LR = {best_lr:.1e}")
    ax.set_xscale("log")
    ax.set_xlabel("Learning Rate", fontsize=12)
    ax.set_ylabel("Validation Loss", fontsize=12)
    ax.set_title("LR Sweep — Tiny Model (Standard Parameterization)", fontsize=13)
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    path = os.path.join(out_dir, "lr_sweep_plot.png")
    fig.savefig(path, dpi=150)
    print(f"\nLR sweep plot saved → {path}")


def main():
    parser = argparse.ArgumentParser(description="Learning rate sweep (standard parameterization)")
    parser.add_argument("--data_dir", default="data/tokenized")
    parser.add_argument("--out_dir", default="checkpoints/lr_sweep")
    parser.add_argument("--lrs", nargs="+", type=float, default=DEFAULT_LRS,
                        help="Learning rates to sweep (default: 7 log-spaced values)")
    parser.add_argument("--micro_batch", type=int, default=16)
    parser.add_argument("--seq_len", type=int, default=512)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="float32")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print("=" * 60)
    print("LEARNING RATE SWEEP — Standard Parameterization (Tiny)")
    print("=" * 60)
    print(f"LRs to try: {args.lrs}")

    results = {}
    for lr in args.lrs:
        val_loss = run_sweep_for_lr(
            lr, args.data_dir, args.out_dir, args.micro_batch,
            args.seq_len, args.device, args.dtype,
        )
        results[lr] = val_loss
        print(f"  LR={lr:.1e}  →  val_loss={val_loss:.4f}")

    valid = {lr: v for lr, v in results.items() if v != float("inf")}
    if not valid:
        print("ERROR: All runs failed.")
        return

    best_lr = min(valid, key=valid.get)
    best_loss = valid[best_lr]

    print(f"\n{'='*60}")
    print(f"BEST LR: {best_lr:.2e}  (val_loss = {best_loss:.4f})")
    print(f"{'='*60}")
    print(f"Use this LR for all models in Part 2: --lr {best_lr:.2e}")

    out = {"results": {str(k): v for k, v in results.items()}, "best_lr": best_lr, "best_val_loss": best_loss}
    with open(os.path.join(args.out_dir, "results.json"), "w") as f:
        json.dump(out, f, indent=2)

    lrs_sorted = sorted(valid.keys())
    losses_sorted = [valid[lr] for lr in lrs_sorted]
    plot_sweep(lrs_sorted, losses_sorted, args.out_dir, best_lr)


if __name__ == "__main__":
    main()
