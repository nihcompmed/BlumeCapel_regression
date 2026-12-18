#!/usr/bin/env python3
"""Plot current-prior two-feature landscapes across gamma and delta.

This plotting script expects output from
``compute_toy_current_prior_landscapes.py``.

Default layout
--------------
The default ``--row-mode triplet`` uses three rows for every sign-prior setting:

* exact BC;
* VG using the same gamma value and no delta;
* BC mean field.

This is scientifically explicit but tall.  For a compact old-style diagnostic,
use

    --row-mode compact

which plots exact BC at delta=0, VG at delta=0, and then BC mean-field rows for
all delta values.  The compact view is easier to scan, but it does not show the
exact BC landscape for every nonzero delta.

For a main-text-sized subset, use

    --row-mode main4

which plots VG, exact BC at delta=0, BC mean field at delta=0, and BC mean field
near delta=-1.099.

For a more compact main-text subset, use

    --row-mode main3

which omits the nonzero-delta BC row.

Run from /Users/duanx3/Documents/VarGarrote after computing grids:

    python Biowulfmirror/biowulf_vg2bc_upload/scripts/plot_toy_current_prior_delta_sweep_landscapes.py
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import os
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = Path(os.environ.get("VG_PROJECT_ROOT", SCRIPT_PATH.parents[3])).expanduser().resolve()
MPLCONFIG_DIR = PROJECT_ROOT / "plotfigures" / ".matplotlib"
MPLCONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIG_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


DEFAULT_INPUT_DIR = (
    PROJECT_ROOT
    / "Biowulfmirror"
    / "biowulf_vg2bc_upload"
    / "results"
    / "toy_current_prior_landscapes"
)
DEFAULT_OUTPUT = PROJECT_ROOT / "plotfigures" / "output" / "fig_toy_current_prior_delta_sweep_triplet.png"
DEFAULT_MANUSCRIPT_PLOTS = PROJECT_ROOT / "Newest overleaf manuscript" / "plots"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--percentile", type=float, default=90.0)
    parser.add_argument("--row-mode", choices=("triplet", "compact", "main4", "main3"), default="triplet")
    parser.add_argument("--copy-to-manuscript-plots", action="store_true")
    parser.add_argument("--manuscript-plots-dir", type=Path, default=DEFAULT_MANUSCRIPT_PLOTS)
    return parser.parse_args()


def gamma_sort_key(panel: dict[str, object]) -> tuple[int, float]:
    gamma = float(panel["gamma"])
    if math.isclose(gamma, math.log(2.0), rel_tol=0.0, abs_tol=1e-10):
        return (3, gamma)
    order = {-20.0: 0, -5.0: 1, 0.0: 2, 5.0: 4, 10.0: 5}
    for key, index in order.items():
        if math.isclose(gamma, key, rel_tol=0.0, abs_tol=1e-10):
            return (index, gamma)
    return (100, gamma)


def pplus_sort_key(value: float) -> tuple[int, float]:
    if math.isclose(value, 0.5, rel_tol=0.0, abs_tol=1e-12):
        return (1, value)
    if value < 0.5:
        return (0, value)
    return (2, value)


def load_panels(input_dir: Path) -> tuple[list[float], list[float], dict[tuple[float, float], dict[str, object]]]:
    manifest_path = input_dir / "toy_current_prior_landscapes_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")
    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    panels = manifest["panels"]
    gamma_values = sorted({float(panel["gamma"]) for panel in panels}, key=lambda gamma: gamma_sort_key({"gamma": gamma}))
    pplus_values = sorted({float(panel["pplus"]) for panel in panels}, key=pplus_sort_key)
    lookup = {(float(panel["gamma"]), float(panel["pplus"])): panel for panel in panels}
    missing = [(gamma, pplus) for gamma in gamma_values for pplus in pplus_values if (gamma, pplus) not in lookup]
    if missing:
        raise ValueError(f"Manifest is missing {len(missing)} gamma/pplus panels, first missing={missing[0]}")
    return gamma_values, pplus_values, lookup


def read_grid(path: Path, value_column: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows: list[tuple[float, float, float]] = []
    with gzip.open(path, "rt", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"w1", "w2", value_column}
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path} missing columns: {sorted(missing)}")
        for row in reader:
            rows.append((float(row["w1"]), float(row["w2"]), float(row[value_column])))
    w1_values = np.asarray(sorted({row[0] for row in rows}), dtype=float)
    w2_values = np.asarray(sorted({row[1] for row in rows}), dtype=float)
    grid = np.full((len(w2_values), len(w1_values)), np.nan, dtype=float)
    w1_index = {value: index for index, value in enumerate(w1_values)}
    w2_index = {value: index for index, value in enumerate(w2_values)}
    for w1, w2, value in rows:
        grid[w2_index[w2], w1_index[w1]] = value
    if not np.all(np.isfinite(grid)):
        raise ValueError(f"Non-finite grid values in {path}")
    return w1_values, w2_values, grid


def panel_grid_path(panel: dict[str, object], input_dir: Path) -> Path:
    path = Path(str(panel["csv_gz"]))
    if path.is_file():
        return path
    fallback = input_dir / "grids" / path.name
    if fallback.is_file():
        return fallback
    raise FileNotFoundError(f"Could not resolve grid path from manifest entry: {path}")


def relative_panel_values(values: np.ndarray, percentile: float) -> np.ndarray:
    shifted = values - float(np.nanmin(values))
    scale = float(np.nanpercentile(shifted, percentile))
    if not np.isfinite(scale) or scale <= 0.0:
        scale = float(np.nanmax(shifted))
    if not np.isfinite(scale) or scale <= 0.0:
        return np.zeros_like(shifted)
    return np.clip(shifted / scale, 0.0, 1.0)


def gamma_label(panel: dict[str, object]) -> str:
    return rf"$\gamma={panel['gamma_label']}$"


def pplus_delta_label(panel: dict[str, object]) -> str:
    delta = float(panel["delta"])
    pplus = float(panel["pplus"])
    if math.isclose(delta, 0.0, rel_tol=0.0, abs_tol=5e-4):
        delta_text = "0"
    else:
        delta_text = f"{delta:.3f}"
    return rf"$\delta={delta_text}$, $\pi_+={pplus:.2f}$"


def delta_only_label(panel: dict[str, object]) -> str:
    delta = float(panel["delta"])
    if math.isclose(delta, 0.0, rel_tol=0.0, abs_tol=5e-4):
        delta_text = "0"
    else:
        delta_text = f"{delta:.3f}"
    return rf"$\delta={delta_text}$"


def pplus_nearest_delta(
    gamma_values: list[float],
    pplus_values: list[float],
    lookup: dict[tuple[float, float], dict[str, object]],
    target_delta: float,
) -> float:
    reference_gamma = gamma_values[0]
    return min(
        pplus_values,
        key=lambda pplus: abs(float(lookup[(reference_gamma, pplus)]["delta"]) - float(target_delta)),
    )


def build_rows(
    row_mode: str,
    gamma_values: list[float],
    pplus_values: list[float],
    lookup: dict[tuple[float, float], dict[str, object]],
) -> list[dict[str, object]]:
    if row_mode == "triplet":
        rows: list[dict[str, object]] = []
        for pplus in pplus_values:
            reference_panel = lookup[(gamma_values[0], pplus)]
            prefix = pplus_delta_label(reference_panel)
            rows.extend(
                [
                    {"pplus": pplus, "column": "exact_bc_nll", "label": prefix + "\nExact BC"},
                    {"pplus": pplus, "column": "vg_mf_aligned_value", "label": prefix + "\nVG"},
                    {"pplus": pplus, "column": "bc_mf_value", "label": prefix + "\nBC"},
                ]
            )
        return rows

    neutral = min(pplus_values, key=lambda value: abs(value - 0.5))
    if row_mode == "main3":
        neutral_panel = lookup[(gamma_values[0], neutral)]
        return [
            {"pplus": neutral, "column": "vg_mf_aligned_value", "label": "VG"},
            {"pplus": neutral, "column": "exact_bc_nll", "label": "Exact BC\n" + delta_only_label(neutral_panel)},
            {"pplus": neutral, "column": "bc_mf_value", "label": "BC\n" + delta_only_label(neutral_panel)},
        ]

    if row_mode == "main4":
        delta_m1099 = pplus_nearest_delta(gamma_values, pplus_values, lookup, target_delta=-1.099)
        neutral_panel = lookup[(gamma_values[0], neutral)]
        delta_panel = lookup[(gamma_values[0], delta_m1099)]
        return [
            {"pplus": neutral, "column": "vg_mf_aligned_value", "label": "VG"},
            {"pplus": neutral, "column": "exact_bc_nll", "label": "Exact BC\n" + delta_only_label(neutral_panel)},
            {"pplus": neutral, "column": "bc_mf_value", "label": "BC\n" + delta_only_label(neutral_panel)},
            {"pplus": delta_m1099, "column": "bc_mf_value", "label": "BC\n" + delta_only_label(delta_panel)},
        ]

    rows = [
        {"pplus": neutral, "column": "exact_bc_nll", "label": r"$\delta=0$, $\pi_+=0.50$" + "\nExact BC"},
        {"pplus": neutral, "column": "vg_mf_aligned_value", "label": r"$\delta=0$, $\pi_+=0.50$" + "\nVG"},
    ]
    for pplus in pplus_values:
        reference_panel = lookup[(gamma_values[0], pplus)]
        rows.append({"pplus": pplus, "column": "bc_mf_value", "label": pplus_delta_label(reference_panel) + "\nBC"})
    return rows


def default_output_for_mode(row_mode: str) -> Path:
    if row_mode == "compact":
        return PROJECT_ROOT / "plotfigures" / "output" / "fig_toy_current_prior_delta_sweep_compact.png"
    if row_mode == "main3":
        return PROJECT_ROOT / "plotfigures" / "output" / "fig_toy_current_prior_delta_sweep_main3.png"
    if row_mode == "main4":
        return PROJECT_ROOT / "plotfigures" / "output" / "fig_toy_current_prior_delta_sweep_main4.png"
    return DEFAULT_OUTPUT


def plot_figure(args: argparse.Namespace) -> Path:
    input_dir = args.input_dir.expanduser().resolve()
    gamma_values, pplus_values, lookup = load_panels(input_dir)
    rows = build_rows(args.row_mode, gamma_values, pplus_values, lookup)
    output = args.output if args.output is not None else default_output_for_mode(args.row_mode)
    output = output.expanduser().resolve()

    if args.row_mode == "triplet":
        row_height = 1.72
    elif args.row_mode in {"main3", "main4"}:
        row_height = 1.85
    else:
        row_height = 1.95
    fig_height = max(7.4, row_height * len(rows) + 1.1)
    fig_width = 15.4

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(
        nrows=len(rows),
        ncols=len(gamma_values),
        figsize=(fig_width, fig_height),
        sharex=True,
        sharey=True,
        squeeze=False,
        constrained_layout=False,
    )
    cmap = plt.get_cmap("viridis_r")
    levels = np.linspace(0.0, 1.0, 26)
    mesh = None

    for row_index, row_spec in enumerate(rows):
        pplus = float(row_spec["pplus"])
        for col_index, gamma in enumerate(gamma_values):
            panel = lookup[(gamma, pplus)]
            path = panel_grid_path(panel, input_dir)
            w1_values, w2_values, values = read_grid(path, str(row_spec["column"]))
            z = relative_panel_values(values, args.percentile)
            w1_grid, w2_grid = np.meshgrid(w1_values, w2_values)
            ax = axes[row_index, col_index]
            mesh = ax.contourf(w1_grid, w2_grid, z, levels=levels, cmap=cmap, vmin=0.0, vmax=1.0)
            ax.contour(w1_grid, w2_grid, z, levels=levels, colors="black", alpha=0.17, linewidths=0.32)
            if row_index == 0:
                ax.set_title(gamma_label(panel), pad=6)
            if col_index == 0:
                if args.row_mode in {"main3", "main4"}:
                    ax.set_ylabel("$w_2$", rotation=90, labelpad=6)
                    ax.text(
                        -0.42,
                        0.5,
                        str(row_spec["label"]),
                        transform=ax.transAxes,
                        ha="right",
                        va="center",
                        fontsize=10,
                    )
                else:
                    ax.set_ylabel(str(row_spec["label"]) + "\n$w_2$", rotation=0, ha="right", va="center", labelpad=58)
            if row_index == len(rows) - 1:
                ax.set_xlabel("$w_1$")
            ax.set_aspect("equal", adjustable="box")
            ax.set_xlim(float(w1_values[0]), float(w1_values[-1]))
            ax.set_ylim(float(w2_values[0]), float(w2_values[-1]))
            ax.tick_params(axis="both", length=2.5, pad=1.5)

    if mesh is None:
        raise RuntimeError("No panels plotted")

    if args.row_mode == "triplet":
        left = 0.17
        top = 0.955
        bottom = 0.065
        cbar_box = [0.34, 0.025, 0.34, 0.018]
    elif args.row_mode in {"main3", "main4"}:
        left = 0.12
        top = 0.945
        bottom = 0.145
        cbar_box = [0.34, 0.052, 0.34, 0.022]
    else:
        left = 0.19
        top = 0.955
        bottom = 0.065
        cbar_box = [0.34, 0.025, 0.34, 0.018]
    fig.subplots_adjust(left=left, right=0.99, top=top, bottom=bottom, wspace=0.075, hspace=0.10)
    cax = fig.add_axes(cbar_box)
    cbar = fig.colorbar(mesh, cax=cax, orientation="horizontal", ticks=[0.0, 1.0])
    cbar.ax.set_xticklabels(["lower relative $F$", "higher relative $F$"], fontsize=9)
    cbar.outline.set_linewidth(0.6)
    if args.row_mode not in {"main3", "main4"}:
        fig.suptitle("Two-feature landscapes under the current BC prior", fontsize=16, y=0.988)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=args.dpi)
    plt.close(fig)
    if args.copy_to_manuscript_plots:
        target = args.manuscript_plots_dir / output.name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(output.read_bytes())
        print(f"wrote {target}")
    return output


def main() -> None:
    args = parse_args()
    output = plot_figure(args)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
