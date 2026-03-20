"""Plot u_t diagnostics from JSON logs produced by NDTM.

Usage:
    python scripts/ut_analysis/plot_diagnostics.py [--exp_root data/exps/ut_analysis]
"""
import argparse
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 9,
    "figure.dpi": 150,
})

COLORS = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
    "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
]

NICE_NAMES = {
    "superres_cold_start": "Super-res (cold start)",
    "superres_warm_start": "Super-res (warm start)",
    "superres_no_reg": "Super-res no-reg (cold)",
    "superres_no_reg_warm": "Super-res no-reg (warm)",
    "rand_inp_cold_start": "Rand-inp (cold start)",
    "rand_inp_warm_start": "Rand-inp (warm start)",
}


def load_diagnostics(exp_root):
    """Find all ut_diagnostics.json files and load them."""
    runs = {}
    exp_root = Path(exp_root)
    for diag_file in sorted(exp_root.rglob("ut_diagnostics.json")):
        # e.g. .../superres_cold_start/ut_logs/ut_diagnostics.json
        variant = diag_file.parent.parent.name
        with open(diag_file) as f:
            data = json.load(f)
        runs[variant] = data
    return runs


def get_series(steps, key):
    """Extract a time series for a given key, skipping missing entries."""
    ts, vals = [], []
    for s in steps:
        if key in s:
            ts.append(s["timestep"])
            vals.append(s[key])
    return np.array(ts), np.array(vals)


def plot_panel(ax, runs, key, ylabel, title, log_scale=False):
    for i, (variant, data) in enumerate(runs.items()):
        ts, vals = get_series(data["steps"], key)
        if len(ts) == 0:
            continue
        label = NICE_NAMES.get(variant, variant)
        ax.plot(ts, vals, label=label, color=COLORS[i % len(COLORS)], linewidth=1.5)
    ax.set_xlabel("Timestep $t$")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if log_scale:
        ax.set_yscale("log")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    ax.invert_xaxis()  # diffusion goes from high t to low t


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_root", default="data/exps/ut_analysis")
    parser.add_argument("--out", default="data/exps/ut_analysis/plots")
    args = parser.parse_args()

    runs = load_diagnostics(args.exp_root)
    if not runs:
        print(f"No diagnostics found in {args.exp_root}")
        return

    print(f"Found {len(runs)} runs: {list(runs.keys())}")

    os.makedirs(args.out, exist_ok=True)

    # ---- Figure 1: Norms ----
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    plot_panel(axes[0, 0], runs, "ut_norm",
               r"$\|u_t\|$", r"Control norm $\|u_t\|$", log_scale=True)

    plot_panel(axes[0, 1], runs, "gamma_ut_norm",
               r"$\|\gamma u_t\|$", r"Scaled control $\|\gamma u_t\|$", log_scale=True)

    plot_panel(axes[1, 0], runs, "relative_perturbation",
               r"$\|\gamma u_t\| / \|x_t\|$",
               "Relative perturbation", log_scale=True)

    plot_panel(axes[1, 1], runs, "cxt_norm",
               r"$\|x_t + \gamma u_t\|$",
               r"Controlled state norm $\|F(x_t, u_t)\|$")

    fig.suptitle("Control norms across diffusion steps", fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "norms.png"), bbox_inches="tight")
    print(f"Saved norms.png")

    # ---- Figure 2: JVP and DPS similarity ----
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    plot_panel(axes[0], runs, "jvp_norm",
               r"$\|J_{u_t} \epsilon_\theta\|$",
               r"JVP norm $\|\nabla_{u_t}\epsilon_\theta\|$", log_scale=True)

    plot_panel(axes[1], runs, "jvp_ratio",
               "JVP / control norm",
               r"Sensitivity ratio $\|J\| / \|u_t\|$", log_scale=True)

    plot_panel(axes[2], runs, "cos_sim_dps",
               r"$\cos(\gamma u_t, \nabla_\mathrm{DPS})$",
               "Cosine similarity with DPS direction")

    fig.suptitle(r"Is $\epsilon_\theta$ sensitive to $u_t$? (JVP analysis)", fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "jvp_analysis.png"), bbox_inches="tight")
    print(f"Saved jvp_analysis.png")

    # ---- Figure 3: Temporal dynamics ----
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    plot_panel(axes[0], runs, "ut_temporal_diff",
               r"$\|u_t - u_{t-1}\|$",
               "Temporal difference between consecutive controls")

    plot_panel(axes[1], runs, "ut_cos_consecutive",
               r"$\cos(u_t, u_{t-1})$",
               "Cosine similarity between consecutive controls")

    plot_panel(axes[2], runs, "learning_rate",
               "LR", "Learning rate schedule")

    fig.suptitle("Temporal dynamics of control signals", fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "temporal.png"), bbox_inches="tight")
    print(f"Saved temporal.png")

    # ---- Figure 4: Weights and coefficients ----
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    plot_panel(axes[0], runs, "w_score",
               r"$w_\mathrm{score}$",
               "Score weight schedule")

    plot_panel(axes[1], runs, "w_control",
               r"$w_\mathrm{control}$",
               "Control weight schedule")

    plot_panel(axes[2], runs, "sigma_t_sq",
               r"$\sigma_t^2$",
               r"Noise variance $\sigma_t^2$", log_scale=True)

    fig.suptitle("Weight schedules and noise variance", fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "weights.png"), bbox_inches="tight")
    print(f"Saved weights.png")

    # ---- Figure 5: Stay in manifold (controlled state range) ----
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    plot_panel(axes[0], runs, "cxt_min",
               "min pixel value", "Controlled state min value")

    plot_panel(axes[1], runs, "cxt_max",
               "max pixel value", "Controlled state max value")

    fig.suptitle("Does controlled state stay in data manifold?", fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "manifold.png"), bbox_inches="tight")
    print(f"Saved manifold.png")

    # ---- Figure 6: Jacobian rank analysis ----
    has_svd = any(
        "jacobian_svd" in s
        for data in runs.values()
        for s in data["steps"]
    )
    if has_svd:
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        # Effective rank over timesteps
        plot_panel(axes[0], runs, "jacobian_eff_rank_90",
                   "Effective rank (90%)",
                   "Effective rank (90% energy)")

        plot_panel(axes[1], runs, "jacobian_eff_rank_99",
                   "Effective rank (99%)",
                   "Effective rank (99% energy)")

        # SVD spectrum at a few timesteps
        ax = axes[2]
        for i, (variant, data) in enumerate(runs.items()):
            label = NICE_NAMES.get(variant, variant)
            # Pick 3 timesteps: early, mid, late
            steps_with_svd = [s for s in data["steps"] if "jacobian_svd" in s]
            if not steps_with_svd:
                continue
            indices = [0, len(steps_with_svd) // 2, -1]
            for idx in indices:
                s = steps_with_svd[idx]
                sv = np.array(s["jacobian_svd"])
                sv_norm = sv / max(sv[0], 1e-10)
                ax.semilogy(range(1, len(sv) + 1), sv_norm,
                           label=f"{label} t={s['timestep']}",
                           linewidth=1.5, alpha=0.8)
        ax.set_xlabel("Singular value index")
        ax.set_ylabel("Normalized singular value")
        ax.set_title("SVD spectrum of Jacobian (selected timesteps)")
        ax.legend(loc="best", fontsize=8)
        ax.grid(True, alpha=0.3)

        fig.suptitle("Jacobian rank analysis — is low-rank parametrization justified?",
                     fontsize=14, y=1.02)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "jacobian_rank.png"), bbox_inches="tight")
        print(f"Saved jacobian_rank.png")

    # ---- Summary table ----
    print("\n=== Summary statistics ===")
    for variant, data in runs.items():
        steps = data["steps"]
        nfe = data.get("total_nfe", "?")
        ut_norms = [s["ut_norm"] for s in steps]
        jvp_norms = [s["jvp_norm"] for s in steps if "jvp_norm" in s]
        cos_dps = [s["cos_sim_dps"] for s in steps if "cos_sim_dps" in s]

        name = NICE_NAMES.get(variant, variant)
        print(f"\n{name}:")
        print(f"  NFE: {nfe}")
        print(f"  ||u_t|| — mean: {np.mean(ut_norms):.4f}, max: {np.max(ut_norms):.4f}")
        if jvp_norms:
            print(f"  JVP norm — mean: {np.mean(jvp_norms):.4f}, max: {np.max(jvp_norms):.4f}")
        if cos_dps:
            print(f"  cos(u_t, DPS) — mean: {np.mean(cos_dps):.4f}, min: {np.min(cos_dps):.4f}")

    plt.close("all")
    print(f"\nAll plots saved to {args.out}/")


if __name__ == "__main__":
    main()
