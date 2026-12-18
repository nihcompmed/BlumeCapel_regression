#!/usr/bin/env python3
"""Diagnostics for why BC soft and hard test errors are close in Task021.

The script makes two non-overwriting figures:

1. A gamma-sweep diagnostic at M_tr=30 using the same validation-hard-error
   selection rule as the manuscript ablation figure.  It plots
   hard-minus-soft test error, an L2 effective coefficient count, and the largest
   coefficient's L1 share.
2. A validation-selected coefficient-mass curve at M_tr=30, using the existing
   coefficient-spectrum aggregate.  It plots C_r, the cumulative L1 mass of the
   top r coefficients, for the four Task021 methods.

Run from the VarGarrote project root:

    python plotfigures/plot_task021_soft_hard_concentration_diagnostics.py \
      --copy-to-manuscript-plots
"""

from __future__ import annotations

import argparse
import math
import os
import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MPLCONFIG_DIR = PROJECT_ROOT / "plotfigures" / ".matplotlib"
MPLCONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIG_DIR))

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


TASK_DIR = (
    PROJECT_ROOT
    / "Biowulfmirror"
    / "bc_biowulftasks"
    / "bc260930_task021_a1a2_mechanism_diagnostics"
)
DEFAULT_GAMMA_CSV = TASK_DIR / "results/analysis_production/gamma_best.csv"
DEFAULT_SPECTRUM_CSV = (
    TASK_DIR
    / "results/analysis_coeff_spectrum_production/validation_selected_coeff_spectrum_top80.csv"
)
DEFAULT_SPECTRUM_SUMMARY_CSV = (
    TASK_DIR
    / "results/analysis_coeff_spectrum_production/validation_selected_coeff_spectrum_summary.csv"
)
DEFAULT_OUT_DIR = PROJECT_ROOT / "plotfigures" / "output"
DEFAULT_MANUSCRIPT_PLOTS = PROJECT_ROOT / "Newest overleaf manuscript" / "plots"

METHODS = [
    ("bc_full", r"BC", "#0072B2"),
    ("bc_no_sign_entropy", r"BC no sign entropy", "#E69F00"),
    ("bc_vg_variance", r"BC + VG variance", "#009E73"),
    ("vg", r"VG", "#8A60C8"),
]
DATASETS = [("A1b", "A1"), ("A2", "A2")]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gamma-csv", type=Path, default=DEFAULT_GAMMA_CSV)
    parser.add_argument("--spectrum-csv", type=Path, default=DEFAULT_SPECTRUM_CSV)
    parser.add_argument("--spectrum-summary-csv", type=Path, default=DEFAULT_SPECTRUM_SUMMARY_CSV)
    parser.add_argument("--mtr", type=int, default=30)
    parser.add_argument("--max-rank", type=int, default=40)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--dpi", type=int, default=450)
    parser.add_argument("--copy-to-manuscript-plots", action="store_true")
    parser.add_argument("--manuscript-plots-dir", type=Path, default=DEFAULT_MANUSCRIPT_PLOTS)
    return parser.parse_args()


def set_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.8,
            "axes.titlesize": 10.6,
            "axes.labelsize": 10.0,
            "xtick.labelsize": 8.6,
            "ytick.labelsize": 8.8,
            "legend.fontsize": 9.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.color": "#d7d7d7",
            "grid.linewidth": 0.65,
            "grid.alpha": 0.72,
            "lines.linewidth": 2.05,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "xtick.major.size": 3.4,
            "ytick.major.size": 3.4,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 450,
        }
    )


def next_available(path: Path) -> Path:
    if not path.exists():
        return path
    for idx in range(2, 100):
        candidate = path.with_name(f"{path.stem}_v{idx:02d}{path.suffix}")
        if not candidate.exists():
            return candidate
    raise FileExistsError(f"Could not find a free versioned filename for {path}")


def save_figure(fig: mpl.figure.Figure, out_stem: Path, dpi: int) -> list[Path]:
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    paths = [next_available(out_stem.with_suffix(".png")), next_available(out_stem.with_suffix(".pdf"))]
    fig.savefig(paths[0], bbox_inches="tight", dpi=dpi)
    fig.savefig(paths[1], bbox_inches="tight")
    plt.close(fig)
    return paths


def copy_to_manuscript(paths: list[Path], manuscript_plots_dir: Path) -> list[Path]:
    manuscript_plots_dir.mkdir(parents=True, exist_ok=True)
    copied = []
    for path in paths:
        target = next_available(manuscript_plots_dir / path.name)
        shutil.copy2(path, target)
        copied.append(target)
    return copied


def gamma_ticks(gammas: np.ndarray) -> list[float]:
    desired = [0.943147, 1.193147, 1.693147, 2.693147, 3.693147, 5.693147, 8.693147, 12.693147, 15.693147]
    ticks = []
    for target in desired:
        val = float(gammas[int(np.argmin(np.abs(gammas - target)))])
        if not ticks or abs(val - ticks[-1]) > 1e-6:
            ticks.append(val)
    return ticks


def read_gamma_selected(gamma_csv: Path, mtr: int) -> pd.DataFrame:
    usecols = [
        "dataset",
        "M",
        "method",
        "repeat",
        "path_seed",
        "direction",
        "gamma_reported",
        "val_hard_err",
        "test_soft_err",
        "test_hard_err",
        "eff_l1",
        "eff_l2",
        "eff_abs_max",
    ]
    df = pd.read_csv(gamma_csv, usecols=usecols)
    df = df[df["M"].astype(int).eq(mtr)].copy()
    sort_cols = [
        "dataset",
        "method",
        "repeat",
        "gamma_reported",
        "val_hard_err",
        "test_hard_err",
        "path_seed",
        "direction",
    ]
    selected = (
        df.sort_values(sort_cols)
        .drop_duplicates(["dataset", "method", "repeat", "gamma_reported"], keep="first")
        .copy()
    )
    selected["hard_minus_soft"] = selected["test_hard_err"] - selected["test_soft_err"]
    selected["effective_coefficient_count"] = (selected["eff_l1"] / selected["eff_l2"]) ** 2
    selected["largest_l1_share"] = selected["eff_abs_max"] / selected["eff_l1"]
    return selected


def summarize_gamma(selected: pd.DataFrame) -> pd.DataFrame:
    metrics = ["hard_minus_soft", "effective_coefficient_count", "largest_l1_share"]
    rows = []
    for (dataset, method, gamma), sub in selected.groupby(["dataset", "method", "gamma_reported"]):
        row = {"dataset": dataset, "method": method, "gamma_reported": float(gamma), "n": len(sub)}
        for metric in metrics:
            vals = sub[metric].astype(float).replace([np.inf, -np.inf], np.nan).dropna()
            row[f"{metric}_mean"] = vals.mean()
            row[f"{metric}_sem"] = vals.std(ddof=1) / math.sqrt(len(vals)) if len(vals) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["dataset", "method", "gamma_reported"])


def plot_gap_concentration(summary: pd.DataFrame, out_dir: Path, dpi: int, mtr: int) -> list[Path]:
    metrics = [
        {
            "key": "hard_minus_soft",
            "title": r"$E_{\mathrm{hard}}-E_{\mathrm{soft}}$",
            "ylim": (-0.02, 0.30),
            "yticks": [0.0, 0.1, 0.2, 0.3],
        },
        {
            "key": "effective_coefficient_count",
            "title": r"$(\sum_i|\hat\alpha_i|)^2/\sum_i\hat\alpha_i^2$",
            "ylim": (2.0, 250.0),
            "yticks": [3, 4, 10, 30, 100, 200],
            "yscale": "log",
        },
        {
            "key": "largest_l1_share",
            "title": r"$\max_i|\hat\alpha_i|/\sum_i|\hat\alpha_i|$",
            "ylim": (0.08, 0.58),
            "yticks": [0.1, 0.2, 0.3, 0.4, 0.5],
        },
    ]
    gammas = np.array(sorted(summary["gamma_reported"].unique()), dtype=float)
    ticks = gamma_ticks(gammas)
    fig, axes = plt.subplots(2, 3, figsize=(12.4, 6.15), sharex=True, constrained_layout=False)
    fig.subplots_adjust(left=0.085, right=0.995, bottom=0.14, top=0.86, wspace=0.30, hspace=0.28)

    for row_idx, (dataset, dataset_label) in enumerate(DATASETS):
        for col_idx, metric in enumerate(metrics):
            ax = axes[row_idx, col_idx]
            for method, label, color in METHODS:
                sub = summary[(summary["dataset"] == dataset) & (summary["method"] == method)].sort_values("gamma_reported")
                x = sub["gamma_reported"].to_numpy(dtype=float)
                mean = sub[f"{metric['key']}_mean"].to_numpy(dtype=float)
                sem = sub[f"{metric['key']}_sem"].to_numpy(dtype=float)
                lower = mean - sem
                upper = mean + sem
                if metric.get("yscale") == "log":
                    lower = np.maximum(lower, 1.8)
                ax.fill_between(x, lower, upper, color=color, alpha=0.12, linewidth=0)
                ax.plot(x, mean, color=color, label=label)

            ax.set_xscale("log")
            ax.set_xlim(float(gammas.min()) * 0.96, float(gammas.max()) * 1.035)
            ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
            if metric.get("yscale") == "log":
                ax.set_yscale("log")
                ax.set_ylim(*metric["ylim"])
                ax.yaxis.set_major_locator(mpl.ticker.FixedLocator(metric["yticks"]))
                ax.yaxis.set_major_formatter(mpl.ticker.FixedFormatter([f"{tick:g}" for tick in metric["yticks"]]))
                ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
                ax.grid(True, which="minor", color="#e7e7e7", linewidth=0.45, alpha=0.55)
            else:
                ax.set_ylim(*metric["ylim"])
                ax.set_yticks(metric["yticks"])
            if row_idx == 0:
                ax.set_title(metric["title"], pad=7)
            if row_idx == 1:
                ax.set_xticks(ticks)
                ax.set_xticklabels([f"{tick:.1f}" for tick in ticks], rotation=34, ha="right")
            else:
                ax.tick_params(labelbottom=False)
            if col_idx == 0:
                ax.text(
                    -0.24,
                    0.5,
                    rf"{dataset_label}" "\n" rf"$M_{{\mathrm{{tr}}}}={mtr}$",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    fontsize=11.0,
                    linespacing=1.18,
                )

    handles, labels = axes.flat[0].get_legend_handles_labels()
    legend = fig.legend(
        handles,
        labels,
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.985),
        frameon=True,
        fancybox=False,
        framealpha=1.0,
        edgecolor="#c6c6c6",
        handlelength=2.4,
        columnspacing=1.6,
        borderpad=0.45,
    )
    legend.get_frame().set_linewidth(0.7)
    fig.supxlabel(r"Reported $\gamma$ (log scale)", y=0.055, fontsize=11.0)
    out_stem = out_dir / "task021_soft_hard_gap_coefficient_concentration_Mtr30_gamma_sweep"
    return save_figure(fig, out_stem, dpi)


def plot_cumulative_mass(spectrum_csv: Path, out_dir: Path, dpi: int, mtr: int, max_rank: int) -> list[Path]:
    df = pd.read_csv(spectrum_csv, usecols=["dataset", "M", "method", "repeat", "rank", "cum_l1_frac"])
    df = df[(df["M"].astype(int).eq(mtr)) & (df["rank"].astype(int).le(max_rank))].copy()
    rows = []
    for (dataset, method, rank), sub in df.groupby(["dataset", "method", "rank"]):
        vals = sub["cum_l1_frac"].astype(float)
        rows.append(
            {
                "dataset": dataset,
                "method": method,
                "rank": int(rank),
                "mean": vals.mean(),
                "sem": vals.std(ddof=1) / math.sqrt(len(vals)) if len(vals) > 1 else 0.0,
            }
        )
    summary = pd.DataFrame(rows).sort_values(["dataset", "method", "rank"])

    fig, axes = plt.subplots(1, 2, figsize=(10.9, 3.65), sharey=True, constrained_layout=False)
    fig.subplots_adjust(left=0.075, right=0.995, bottom=0.22, top=0.79, wspace=0.12)
    for ax, (dataset, dataset_label) in zip(axes, DATASETS):
        for method, label, color in METHODS:
            sub = summary[(summary["dataset"] == dataset) & (summary["method"] == method)]
            x = sub["rank"].to_numpy(dtype=float)
            mean = sub["mean"].to_numpy(dtype=float)
            sem = sub["sem"].to_numpy(dtype=float)
            ax.fill_between(x, np.maximum(mean - sem, 0.0), np.minimum(mean + sem, 1.0), color=color, alpha=0.12, linewidth=0)
            ax.plot(x, mean, color=color, label=label)
        ax.axvline(4, color="#555555", linestyle=":", linewidth=1.0)
        ax.set_title(rf"{dataset_label}, $M_{{\mathrm{{tr}}}}={mtr}$", pad=7)
        ax.set_xlim(1, max_rank)
        ax.set_ylim(0, 1.02)
        ax.set_xticks([1, 4, 10, 20, 30, 40])
        ax.set_xlabel(r"Coefficient rank $r$")
    axes[0].set_ylabel(r"$C_r=\sum_{j\leq r}|\hat\alpha|_{(j)}/\sum_i|\hat\alpha_i|$")
    handles, labels = axes[0].get_legend_handles_labels()
    legend = fig.legend(
        handles,
        labels,
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        frameon=True,
        fancybox=False,
        framealpha=1.0,
        edgecolor="#c6c6c6",
        handlelength=2.4,
        columnspacing=1.6,
        borderpad=0.45,
    )
    legend.get_frame().set_linewidth(0.7)
    out_stem = out_dir / "task021_validation_selected_cumulative_coeff_mass_Mtr30_fourmethods"
    return save_figure(fig, out_stem, dpi)


def write_topk_mass_table(spectrum_summary_csv: Path, out_dir: Path, mtr: int) -> Path:
    df = pd.read_csv(spectrum_summary_csv)
    df = df[df["M"].astype(int).eq(mtr)].copy()
    grouped = (
        df.groupby(["dataset", "method"])
        .agg(
            K_mean=("K", "mean"),
            l1_topK_mean=("l1_mass_topK_frac", "mean"),
            l1_top4_mean=("l1_mass_top4_frac", "mean"),
            l1_top10_mean=("l1_mass_top10_frac", "mean"),
            test_hard_err_mean=("test_hard_err", "mean"),
        )
        .reset_index()
    )
    out = next_available(out_dir / "task021_validation_selected_coeff_mass_Mtr30_fourmethods_table.csv")
    grouped.to_csv(out, index=False)
    return out


def main() -> None:
    args = parse_args()
    set_style()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    selected = read_gamma_selected(args.gamma_csv, args.mtr)
    gamma_summary = summarize_gamma(selected)
    gamma_summary_path = next_available(
        args.out_dir / "task021_soft_hard_gap_coefficient_concentration_Mtr30_gamma_sweep_summary.csv"
    )
    gamma_summary.to_csv(gamma_summary_path, index=False)
    print(f"summary: {gamma_summary_path}")

    paths = []
    paths.extend(plot_gap_concentration(gamma_summary, args.out_dir, args.dpi, args.mtr))
    paths.extend(plot_cumulative_mass(args.spectrum_csv, args.out_dir, args.dpi, args.mtr, args.max_rank))
    topk_table = write_topk_mass_table(args.spectrum_summary_csv, args.out_dir, args.mtr)
    print(f"table: {topk_table}")

    for path in paths:
        print(f"wrote: {path}")
    if args.copy_to_manuscript_plots:
        for path in copy_to_manuscript(paths, args.manuscript_plots_dir):
            print(f"copied: {path}")


if __name__ == "__main__":
    main()
