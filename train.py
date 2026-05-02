import argparse
import contextlib
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn

from model.transformer import Transformer, TransformerConfig


def get_device(requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_data(data_dir: str):
    train_path = os.path.join(data_dir, "train.bin")
    val_path = os.path.join(data_dir, "val.bin")
    train_data = np.memmap(train_path, dtype=np.uint16, mode="r")
    val_data = np.memmap(val_path, dtype=np.uint16, mode="r")
    return train_data, val_data


def get_batch(data: np.ndarray, batch_size: int, seq_len: int, device: str):
    ix = torch.randint(len(data) - seq_len, (batch_size,))
    x = torch.stack([
        torch.from_numpy(data[i : i + seq_len].astype(np.int64)) for i in ix
    ])
    y = torch.stack([
        torch.from_numpy(data[i + 1 : i + seq_len + 1].astype(np.int64)) for i in ix
    ])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(
    model: nn.Module,
    val_data: np.ndarray,
    eval_iters: int,
    micro_batch: int,
    seq_len: int,
    device: str,
) -> float:
    model.eval()
    losses = []
    for _ in range(eval_iters):
        x, y = get_batch(val_data, micro_batch, seq_len, device)
        _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return float(np.mean(losses))


def cosine_lr(step: int, warmup: int, total: int, lr_max: float, lr_min: float) -> float:
    if step < warmup:
        return lr_max * step / max(1, warmup)
    if step >= total:
        return lr_min
    progress = (step - warmup) / max(1, total - warmup)
    return lr_min + 0.5 * (1.0 + math.cos(math.pi * progress)) * (lr_max - lr_min)


def gpu_mem_mb(device: str) -> float:
    if device == "cuda":
        return torch.cuda.max_memory_allocated() / 1e6
    return 0.0


def train(
    config_path: str,
    data_dir: str,
    out_dir: str,
    lr: float,
    batch_size_tokens: int,
    micro_batch: int,
    seq_len: int,
    epochs: int,
    warmup_iters: int,
    grad_clip: float,
    weight_decay: float,
    beta1: float,
    beta2: float,
    eval_interval: int,
    eval_iters: int,
    device_str: str,
    dtype_str: str,
    compile_model: bool,
):
    os.makedirs(out_dir, exist_ok=True)
    device = get_device(device_str)
    print(f"Device: {device}")

    ptdtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[dtype_str]
    if device == "cuda":
        ctx = torch.autocast(device_type="cuda", dtype=ptdtype)
    else:
        ctx = contextlib.nullcontext()

    with open(config_path) as f:
        cfg_dict = json.load(f)

    special_tok_path = os.path.join(data_dir, "special_tokens.json")
    if os.path.exists(special_tok_path):
        with open(special_tok_path) as f:
            sp = json.load(f)
        cfg_dict["vocab_size"] = sp["vocab_size"]

    config = TransformerConfig.from_dict(cfg_dict)
    config.max_seq_len = seq_len

    model = Transformer(config).to(device)
    if compile_model and hasattr(torch, "compile"):
        model = torch.compile(model)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {config.name}  |  params: {n_params:,}")

    train_data, val_data = load_data(data_dir)
    print(f"Train tokens: {len(train_data):,}  |  Val tokens: {len(val_data):,}")

    grad_accum = max(1, batch_size_tokens // (micro_batch * seq_len))
    print(f"Grad accum: {grad_accum}  (effective batch = {grad_accum * micro_batch * seq_len:,} tokens)")

    tokens_per_iter = grad_accum * micro_batch * seq_len
    total_iters = epochs * (len(train_data) // tokens_per_iter)
    print(f"Total iters: {total_iters:,}  |  Tokens per iter: {tokens_per_iter:,}")

    decay_params = [p for p in model.parameters() if p.dim() >= 2]
    nodecay_params = [p for p in model.parameters() if p.dim() < 2]
    optimizer = torch.optim.AdamW(
        [{"params": decay_params, "weight_decay": weight_decay},
         {"params": nodecay_params, "weight_decay": 0.0}],
        lr=lr, betas=(beta1, beta2),
    )
    scaler = torch.amp.GradScaler(enabled=(ptdtype == torch.float16 and device == "cuda"))

    train_losses = []
    val_losses = []
    best_val_loss = float("inf")
    t0 = time.time()
    t_start = t0
    total_tokens_seen = 0

    model.train()
    step = 0

    while step < total_iters:
        current_lr = cosine_lr(step, warmup_iters, total_iters, lr, lr * 0.1)
        for pg in optimizer.param_groups:
            pg["lr"] = current_lr

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for _ in range(grad_accum):
            x, y = get_batch(train_data, micro_batch, seq_len, device)
            with ctx:
                _, loss = model(x, y)
                loss = loss / grad_accum
            scaler.scale(loss).backward()
            accum_loss += loss.item()

        if grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

        scaler.step(optimizer)
        scaler.update()

        total_tokens_seen += tokens_per_iter
        train_losses.append({"step": step, "loss": accum_loss, "lr": current_lr})

        if step % eval_interval == 0 or step == total_iters - 1:
            val_loss = estimate_loss(model, val_data, eval_iters, micro_batch, seq_len, device)
            elapsed = time.time() - t0
            mem = gpu_mem_mb(device)
            tps = tokens_per_iter / elapsed * eval_interval if step > 0 else 0
            print(
                f"step {step:6d}/{total_iters}  "
                f"train={accum_loss:.4f}  val={val_loss:.4f}  "
                f"lr={current_lr:.2e}  "
                f"tok/s={tps:.0f}  mem={mem:.0f}MB"
            )
            val_losses.append({"step": step, "val_loss": val_loss})
            t0 = time.time()

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                ckpt = {
                    "model": model.state_dict(),
                    "config": cfg_dict,
                    "step": step,
                    "val_loss": val_loss,
                    "n_params": n_params,
                }
                torch.save(ckpt, os.path.join(out_dir, "best.pt"))

        step += 1

    final_ckpt = {
        "model": model.state_dict(),
        "config": cfg_dict,
        "step": step,
        "val_loss": best_val_loss,
        "n_params": n_params,
    }
    torch.save(final_ckpt, os.path.join(out_dir, "final.pt"))

    wall_time = time.time() - t_start
    avg_tps = total_tokens_seen / wall_time

    stats = {
        "model_name": config.name,
        "n_params": n_params,
        "best_val_loss": best_val_loss,
        "final_train_loss": train_losses[-1]["loss"] if train_losses else None,
        "wall_time_seconds": wall_time,
        "avg_tokens_per_second": avg_tps,
        "gpu_memory_mb": gpu_mem_mb(device),
        "total_tokens_trained": total_tokens_seen,
        "lr": lr,
        "train_losses": train_losses,
        "val_losses": val_losses,
        "config": cfg_dict,
    }
    stats_path = os.path.join(out_dir, "train_stats.json")
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)

    print(f"\nDone. best_val_loss={best_val_loss:.4f}  wall_time={wall_time:.0f}s  tok/s={avg_tps:.0f}")
    print(f"Checkpoints in: {out_dir}/")
    return stats


def parse_args():
    p = argparse.ArgumentParser(description="Train standard Transformer on SVG data")
    p.add_argument("--config", required=True, help="Path to model config JSON (e.g. configs/tiny.json)")
    p.add_argument("--data_dir", default="data/tokenized", help="Directory with train.bin, val.bin")
    p.add_argument("--out_dir", required=True, help="Output directory for checkpoints and stats")
    p.add_argument("--lr", type=float, default=3e-4, help="Peak learning rate")
    p.add_argument("--batch_size_tokens", type=int, default=131072,
                   help="Total tokens per optimizer step (default: 131072 = 128K)")
    p.add_argument("--micro_batch", type=int, default=16,
                   help="Sequences per GPU forward pass (default: 16)")
    p.add_argument("--seq_len", type=int, default=512, help="Context window length")
    p.add_argument("--epochs", type=int, default=1, help="Number of epochs (default: 1 for scaling study)")
    p.add_argument("--warmup_iters", type=int, default=100)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.95)
    p.add_argument("--eval_interval", type=int, default=500)
    p.add_argument("--eval_iters", type=int, default=50)
    p.add_argument("--device", default="auto")
    p.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    p.add_argument("--compile", action="store_true", help="Use torch.compile (PyTorch 2.0+)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(
        config_path=args.config,
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        lr=args.lr,
        batch_size_tokens=args.batch_size_tokens,
        micro_batch=args.micro_batch,
        seq_len=args.seq_len,
        epochs=args.epochs,
        warmup_iters=args.warmup_iters,
        grad_clip=args.grad_clip,
        weight_decay=args.weight_decay,
        beta1=args.beta1,
        beta2=args.beta2,
        eval_interval=args.eval_interval,
        eval_iters=args.eval_iters,
        device_str=args.device,
        dtype_str=args.dtype,
        compile_model=args.compile,
    )
