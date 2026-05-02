import argparse
import json
import os
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit


plt.rcParams.update({"font.size": 11, "figure.dpi": 150})


def power_law(N, a, alpha, c):
    return a * np.array(N) ** (-alpha) + c


def fit_power_law(params: list[float], losses: list[float]):
    N = np.array(params, dtype=float)
    L = np.array(losses, dtype=float)

    p0 = [10.0, 0.07, 1.0]
    bounds = ([0, 0, 0], [1e6, 10, 10])

    try:
        popt, pcov = curve_fit(power_law, N, L, p0=p0, bounds=bounds, maxfev=20000)
        perr = np.sqrt(np.diag(pcov))
    except RuntimeError:
        print("  WARNING: curve_fit did not converge. Falling back to log-linear fit.")
        log_N = np.log(N)
        log_L = np.log(L)
        coeffs = np.polyfit(log_N, log_L, 1)
        alpha = -coeffs[0]
        a = np.exp(coeffs[1])
        popt = np.array([a, alpha, 0.0])
        perr = np.array([np.nan, np.nan, np.nan])

    return popt, perr


def load_stats(dirs: list[str]) -> list[dict]:
    records = []
    for d in dirs:
        stats_path = os.path.join(d, "train_stats.json")
        if not os.path.exists(stats_path):
            print(f"  WARNING: no train_stats.json in {d}, skipping.")
            continue
        with open(stats_path) as f:
            stats = json.load(f)
        records.append(stats)
    records.sort(key=lambda r: r["n_params"])
    return records


def extrapolate(popt: np.ndarray, perr: np.ndarray, N_extrap: float, n_data: int):
    a, alpha, c = popt
    pred = power_law(N_extrap, a, alpha, c)

    da = N_extrap ** (-alpha)
    dalpha = -a * np.log(N_extrap) * N_extrap ** (-alpha)
    dc = 1.0
    grad = np.array([da, dalpha, dc])
    pcov_valid = np.zeros((3, 3))
    for i in range(3):
        if not np.isnan(perr[i]):
            pcov_valid[i, i] = perr[i] ** 2
    variance = grad @ pcov_valid @ grad
    ci = 2.0 * np.sqrt(variance) if variance >= 0 else np.nan
    return float(pred), float(ci)


def plot_scaling(records: list[dict], popt: np.ndarray, label: str,
                 color: str, ax, marker: str = "o"):
    params = [r["n_params"] for r in records]
    losses = [r["best_val_loss"] for r in records]

    ax.scatter(params, losses, color=color, marker=marker, s=80, zorder=5, label=f"{label} (measured)")

    N_fit = np.logspace(np.log10(min(params) * 0.8), np.log10(max(params) * 1.2), 300)
    L_fit = power_law(N_fit, *popt)
    a, alpha, c = popt
    ax.plot(N_fit, L_fit, color=color, linestyle="--", linewidth=1.8,
            label=f"{label} fit: α={alpha:.3f}")


def make_scaling_plot_sp(records, popt, perr, out_dir):
    fig, ax = plt.subplots(figsize=(8, 5))
    plot_scaling(records, popt, "SP", "steelblue", ax)
    ax.set_xscale("log")
    ax.set_xlabel("Number of Parameters (N)", fontsize=12)
    ax.set_ylabel("Validation Loss after 1 Epoch", fontsize=12)
    ax.set_title("SVG Transformer Scaling Law (Standard Parameterization)", fontsize=13)
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    path = os.path.join(out_dir, "scaling_sp.png")
    fig.savefig(path)
    print(f"SP scaling plot → {path}")


def make_comparison_plot(sp_records, sp_popt, mup_records, mup_popt, out_dir):
    fig, ax = plt.subplots(figsize=(9, 5))
    plot_scaling(sp_records, sp_popt, "SP (fixed LR)", "steelblue", ax, marker="o")
    if mup_records and mup_popt is not None:
        plot_scaling(mup_records, mup_popt, "µP", "darkorange", ax, marker="s")
    ax.set_xscale("log")
    ax.set_xlabel("Number of Parameters (N)", fontsize=12)
    ax.set_ylabel("Validation Loss after 1 Epoch", fontsize=12)
    ax.set_title("Scaling: Standard Parameterization vs. µP", fontsize=13)
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    path = os.path.join(out_dir, "scaling_sp_vs_mup.png")
    fig.savefig(path)
    print(f"SP vs µP comparison plot → {path}")


def make_training_curves(records: list[dict], out_dir: str, tag: str = "sp"):
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(records)))
    for rec, color in zip(records, colors):
        train_losses = rec.get("train_losses", [])
        if not train_losses:
            continue
        steps = [r["step"] for r in train_losses]
        losses = [r["loss"] for r in train_losses]
        ax.plot(steps, losses, color=color, linewidth=1.2, alpha=0.9,
                label=rec.get("model_name", "?"))
    ax.set_xlabel("Step", fontsize=12)
    ax.set_ylabel("Training Loss", fontsize=12)
    ax.set_title(f"Training Curves — {tag.upper()}", fontsize=13)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    path = os.path.join(out_dir, f"training_curves_{tag}.png")
    fig.savefig(path)
    print(f"Training curves → {path}")


def main():
    parser = argparse.ArgumentParser(description="Scaling law analysis and plots")
    parser.add_argument("--sp_dirs", nargs="+", required=True,
                        help="Checkpoint dirs for standard-parameterization models (smallest to largest)")
    parser.add_argument("--mup_dirs", nargs="*", default=[],
                        help="Checkpoint dirs for µP models (optional)")
    parser.add_argument("--out_dir", default="plots")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print("\nLoading SP checkpoints ...")
    sp_records = load_stats(args.sp_dirs)
    if len(sp_records) < 2:
        print("Need at least 2 SP model checkpoints to fit a scaling law.")
        return

    sp_params = [r["n_params"] for r in sp_records]
    sp_losses = [r["best_val_loss"] for r in sp_records]

    print("\nSP results:")
    for r in sp_records:
        print(f"  {r['model_name']:10s}  N={r['n_params']:,}  val_loss={r['best_val_loss']:.4f}")

    print("\nFitting SP power law L = a · N^(-α) + c ...")
    sp_popt, sp_perr = fit_power_law(sp_params, sp_losses)
    a_sp, alpha_sp, c_sp = sp_popt
    print(f"  a={a_sp:.4f}  α={alpha_sp:.4f}  c={c_sp:.4f}")

    N_xl = max(sp_params)
    N_extrap = N_xl * 10
    pred_loss, pred_ci = extrapolate(sp_popt, sp_perr, N_extrap, len(sp_records))
    print(f"\nExtrapolation (SP): N={N_extrap:,} → predicted loss = {pred_loss:.4f} ± {pred_ci:.4f}")

    make_scaling_plot_sp(sp_records, sp_popt, sp_perr, args.out_dir)
    make_training_curves(sp_records, args.out_dir, tag="sp")

    mup_records = []
    mup_popt = None
    mup_perr = None

    if args.mup_dirs:
        print("\nLoading µP checkpoints ...")
        mup_records = load_stats(args.mup_dirs)
        if len(mup_records) >= 2:
            mup_params = [r["n_params"] for r in mup_records]
            mup_losses = [r["best_val_loss"] for r in mup_records]
            print("\nµP results:")
            for r in mup_records:
                print(f"  {r['model_name']:15s}  N={r['n_params']:,}  val_loss={r['best_val_loss']:.4f}")
            print("\nFitting µP power law ...")
            mup_popt, mup_perr = fit_power_law(mup_params, mup_losses)
            a_mu, alpha_mu, c_mu = mup_popt
            print(f"  a={a_mu:.4f}  α={alpha_mu:.4f}  c={c_mu:.4f}")

            N_extrap_mup = max(mup_params) * 10
            pred_loss_mup, pred_ci_mup = extrapolate(mup_popt, mup_perr, N_extrap_mup, len(mup_records))
            print(f"Extrapolation (µP): N={N_extrap_mup:,} → predicted loss = {pred_loss_mup:.4f} ± {pred_ci_mup:.4f}")

            make_training_curves(mup_records, args.out_dir, tag="mup")

    make_comparison_plot(sp_records, sp_popt, mup_records, mup_popt, args.out_dir)

    report = {
        "sp": {
            "params": sp_params,
            "val_losses": sp_losses,
            "fit": {"a": float(a_sp), "alpha": float(alpha_sp), "c": float(c_sp)},
            "fit_stderr": {"a": float(sp_perr[0]), "alpha": float(sp_perr[1]), "c": float(sp_perr[2])},
            "extrapolation": {
                "N": N_extrap,
                "predicted_loss": pred_loss,
                "ci_95": pred_ci,
            },
        },
    }
    if mup_popt is not None:
        report["mup"] = {
            "params": mup_params,
            "val_losses": mup_losses,
            "fit": {"a": float(mup_popt[0]), "alpha": float(mup_popt[1]), "c": float(mup_popt[2])},
        }

    report_path = os.path.join(args.out_dir, "scaling_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nScaling report → {report_path}")

    print("\n" + "=" * 60)
    print(f"SP  scaling exponent α = {alpha_sp:.4f}")
    if mup_popt is not None:
        print(f"µP  scaling exponent α = {mup_popt[1]:.4f}")
    print(f"SP  extrapolation (10× XL, N={N_extrap:,}): loss = {pred_loss:.4f} ± {pred_ci:.4f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
