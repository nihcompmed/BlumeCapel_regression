#!/usr/bin/env python3
"""Plot Task021 BC distributions of m_i, p_i, and |2p_i-1|.

This uses the existing Task021 BC p-anatomy aggregate.  The local aggregate has
feature-level records for the BC-selected support and for the true features, not
for all 600 features.  The default figure therefore focuses on the selected
support at M_tr=30, which is the relevant object for explaining why BC hard and
soft prediction errors are close.

Run from the VarGarrote project root:

    python plotfigures/plot_task021_bc_mpq_distributions_Mtr30.py \
      --copy-to-manuscript-plots

The script saves versioned filenames and never overwrites existing figures.
"""

from __future__ import annotations

import argparse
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
DEFAULT_ROWS_CSV = (
    TASK_DIR
    / "results/analysis_bc_p_anatomy_by_gamma_production/bc_p_anatomy_by_gamma_rows.csv"
)
DEFAULT_OUT_DIR = PROJECT_ROOT / "plotfigures" / "output"
DEFAULT_MANUSCRIPT_PLOTS = PROJECT_ROOT / "Newest overleaf manuscript" / "plots"

DATASETS = [("A1b", "A1"), ("A2", "A2")]
VARIABLES = [
    ("m", r"$m_i$"),
    ("p", r"$p_i$"),
    ("abs_q", r"$|2p_i-1|$"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows-csv", type=Path, default=DEFAULT_ROWS_CSV)
    parser.add_argument("--mtr", type=int, default=30)
    parser.add_argument("--row-type", choices=["selected", "true"], default="selected")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--dpi", type=int, default=450)
    parser.add_argument("--copy-to-manuscript-plots", action="store_true")
    parser.add_argument("--manuscript-plots-dir", type=Path, default=DEFAULT_MANUSCRIPT_PLOTS)
    return parser.parse_args()


def set_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.7,
            "axes.titlesize": 10.8,
            "axes.labelsize": 10.0,
            "xtick.labelsize": 8.3,
            "ytick.labelsize": 8.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.color": "#d7d7d7",
            "grid.linewidth": 0.65,
            "grid.alpha": 0.72,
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


def read_rows(rows_csv: Path, mtr: int, row_type: str) -> pd.DataFrame:
    usecols = ["dataset", "M", "gamma_reported", "row_type", "m", "p", "abs_q"]
    df = pd.read_csv(rows_csv, usecols=usecols)
    df = df[(df["M"].astype(int).eq(mtr)) & (df["row_type"].eq(row_type))].copy()
    if df.empty:
        raise ValueError(f"No rows found for M_tr={mtr}, row_type={row_type} in {rows_csv}")
    return df


def violin_quantiles(values: np.ndarray) -> list[float]:
    if len(values) < 3:
        return []
    return [0.25, 0.5, 0.75]


def draw_violin_panel(
    ax: mpl.axes.Axes,
    df: pd.DataFrame,
    dataset: str,
    variable: str,
    gammas: list[float],
    *,
    fill_color: str,
) -> None:
    data = [
        df[(df["dataset"].eq(dataset)) & (np.isclose(df["gamma_reported"], gamma))][variable]
        .astype(float)
        .to_numpy()
        for gamma in gammas
    ]
    positions = np.arange(1, len(gammas) + 1, dtype=float)
    parts = ax.violinplot(
        data,
        positions=positions,
        widths=0.76,
        showmeans=False,
        showextrema=False,
        showmedians=False,
    )
    for body in parts["bodies"]:
        body.set_facecolor(fill_color)
        body.set_edgecolor(fill_color)
        body.set_alpha(0.28)
        body.set_linewidth(0.7)

    for pos, vals in zip(positions, data):
        if len(vals) == 0:
            continue
        q25, med, q75 = np.quantile(vals, [0.25, 0.5, 0.75])
        ax.plot([pos - 0.25, pos + 0.25], [med, med], color=fill_color, linewidth=1.7)
        ax.plot([pos, pos], [q25, q75], color=fill_color, linewidth=2.4, alpha=0.95)

    ax.set_ylim(-0.03, 1.03)
    ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlim(0.35, len(gammas) + 0.65)
    ax.set_xticks(positions)
    ax.set_xticklabels([f"{gamma:.1f}" for gamma in gammas], rotation=34, ha="right")


def plot_distribution(df: pd.DataFrame, out_dir: Path, dpi: int, mtr: int, row_type: str) -> list[Path]:
    gammas = sorted(float(gamma) for gamma in df["gamma_reported"].unique())
    fig, axes = plt.subplots(2, 3, figsize=(12.6, 6.05), sharex=True, sharey=True, constrained_layout=False)
    fig.subplots_adjust(left=0.075, right=0.995, bottom=0.135, top=0.89, wspace=0.18, hspace=0.22)

    colors = {"A1b": "#0072B2", "A2": "#009E73"}
    for row_idx, (dataset, dataset_label) in enumerate(DATASETS):
        for col_idx, (variable, label) in enumerate(VARIABLES):
            ax = axes[row_idx, col_idx]
            draw_violin_panel(ax, df, dataset, variable, gammas, fill_color=colors[dataset])
            if row_idx == 0:
                ax.set_title(label, pad=7)
            if row_idx == 1:
                ax.set_xlabel(r"Reported $\gamma$")
            else:
                ax.tick_params(labelbottom=False)
            if col_idx == 0:
                ax.text(
                    -0.23,
                    0.5,
                    rf"{dataset_label}" "\n" rf"$M_{{\mathrm{{tr}}}}={mtr}$",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    fontsize=11.0,
                    linespacing=1.18,
                )

    out_stem = out_dir / f"task021_bc_{row_type}_support_m_p_absq_distributions_Mtr30"
    return save_figure(fig, out_stem, dpi)


def write_summary(df: pd.DataFrame, out_dir: Path, mtr: int, row_type: str) -> Path:
    rows = []
    for (dataset, gamma), sub in df.groupby(["dataset", "gamma_reported"]):
        row = {"dataset": dataset, "gamma_reported": gamma, "n": len(sub)}
        for variable in ["m", "p", "abs_q"]:
            vals = sub[variable].astype(float)
            row[f"{variable}_median"] = vals.median()
            row[f"{variable}_q25"] = vals.quantile(0.25)
            row[f"{variable}_q75"] = vals.quantile(0.75)
        rows.append(row)
    summary = pd.DataFrame(rows).sort_values(["dataset", "gamma_reported"])
    out = next_available(out_dir / f"task021_bc_{row_type}_support_m_p_absq_distributions_Mtr30_summary.csv")
    summary.to_csv(out, index=False)
    return out


def main() -> None:
    args = parse_args()
    set_style()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    df = read_rows(args.rows_csv, args.mtr, args.row_type)
    summary_path = write_summary(df, args.out_dir, args.mtr, args.row_type)
    print(f"summary: {summary_path}")
    paths = plot_distribution(df, args.out_dir, args.dpi, args.mtr, args.row_type)
    for path in paths:
        print(f"wrote: {path}")
    if args.copy_to_manuscript_plots:
        for path in copy_to_manuscript(paths, args.manuscript_plots_dir):
            print(f"copied: {path}")


if __name__ == "__main__":
    main()
