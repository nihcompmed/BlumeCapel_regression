#!/usr/bin/env python3
"""Supplemental mechanism plots for the current-prior two-feature toy run.

The script reads the manifest/grids written by
``compute_toy_current_prior_landscapes.py`` and creates:

* a horizontal ``w2 ~= 1`` slice of deterministic candidate-state free energies
  for the three visually important cases: ``w1 + w2``, ``w1 only``, and
  ``w1 - w2``;
* a categorical heatmap showing which global case minimizes the stored
  landscape at each ``(w1, w2)`` grid point.

These are intended as supplementary figures: larger typography, no suptitle,
and explicit axis labels.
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
from matplotlib.colors import BoundaryNorm, ListedColormap
import numpy as np

from compute_toy_current_prior_landscapes import make_toy_data, log_z_bc, log_z_vg


DEFAULT_INPUT_DIR = (
    PROJECT_ROOT
    / "Biowulfmirror"
    / "biowulf_vg2bc_upload"
    / "results"
    / "toy_current_prior_landscapes"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "Biowulfmirror" / "biowulf_vg2bc_upload" / "figures"

CASE_ORDER = ("sum", "w1", "w2", "subtract", "zero", "negative")
CASE_LABELS = {
    "sum": r"$w_1+w_2$",
    "w1": r"$w_1$ only",
    "w2": r"$w_2$ only",
    "subtract": r"$w_1-w_2$",
    "zero": "zero",
    "negative": "negative",
}
CASE_COLORS = {
    "sum": "#0072B2",
    "w1": "#E69F00",
    "w2": "#009E73",
    "subtract": "#D55E00",
    "zero": "#B8B8B8",
    "negative": "#CC79A7",
}
SLICE_CASES = (
    ("sum", (1.0, 1.0), (1.0, 1.0), (1, 1)),
    ("w1", (1.0, 0.0), (1.0, 0.0), (1, 1)),
    ("subtract", (1.0, -1.0), (1.0, 1.0), (1, -1)),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--slice-w2", type=float, default=0.98)
    parser.add_argument("--slice-window", type=float, default=45.0)
    parser.add_argument("--slice-pplus-values", default="0.50,0.90")
    parser.add_argument("--heatmap-pplus-values", default="0.50,0.90")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--allow-overwrite", action="store_true")
    return parser.parse_args()


def next_available(path: Path, allow_overwrite: bool) -> Path:
    if allow_overwrite or not path.exists():
        return path
    stem = path.stem
    suffix = path.suffix
    for index in range(2, 1000):
        candidate = path.with_name(f"{stem}_v{index}{suffix}")
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"Could not find available output filename for {path}")


def parse_float_list(text: str) -> list[float]:
    values = [float(item.strip()) for item in text.split(",") if item.strip()]
    if not values:
        raise ValueError("Expected at least one value")
    return values


def gamma_sort_key(gamma: float) -> tuple[int, float]:
    if math.isclose(gamma, math.log(2.0), rel_tol=0.0, abs_tol=1e-10):
        return (3, gamma)
    order = {-20.0: 0, -5.0: 1, 0.0: 2, 5.0: 4, 10.0: 5}
    for key, index in order.items():
        if math.isclose(gamma, key, rel_tol=0.0, abs_tol=1e-10):
            return (index, gamma)
    return (100, gamma)


def load_manifest(input_dir: Path) -> tuple[list[float], list[float], dict[tuple[float, float], dict[str, object]]]:
    manifest_path = input_dir / "toy_current_prior_landscapes_manifest.json"
    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    panels = manifest["panels"]
    gamma_values = sorted({float(panel["gamma"]) for panel in panels}, key=gamma_sort_key)
    pplus_values = sorted({float(panel["pplus"]) for panel in panels})
    lookup = {(float(panel["gamma"]), float(panel["pplus"])): panel for panel in panels}
    return gamma_values, pplus_values, lookup


def nearest_available(requested: float, available: list[float]) -> float:
    return min(available, key=lambda value: abs(value - requested))


def panel_grid_path(panel: dict[str, object], input_dir: Path) -> Path:
    path = Path(str(panel["csv_gz"]))
    if path.is_file():
        return path
    fallback = input_dir / "grids" / path.name
    if fallback.is_file():
        return fallback
    raise FileNotFoundError(f"Could not resolve grid path from manifest entry: {path}")


def read_grid(path: Path) -> tuple[np.ndarray, np.ndarray, list[dict[str, str]]]:
    rows: list[dict[str, str]] = []
    with gzip.open(path, "rt", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows.append(row)
    w1_values = np.asarray(sorted({float(row["w1"]) for row in rows}), dtype=float)
    w2_values = np.asarray(sorted({float(row["w2"]) for row in rows}), dtype=float)
    return w1_values, w2_values, rows


def rows_to_case_grid(
    rows: list[dict[str, str]],
    w1_values: np.ndarray,
    w2_values: np.ndarray,
    classifier,
) -> np.ndarray:
    case_to_index = {case: index for index, case in enumerate(CASE_ORDER)}
    w1_index = {value: index for index, value in enumerate(w1_values)}
    w2_index = {value: index for index, value in enumerate(w2_values)}
    grid = np.full((len(w2_values), len(w1_values)), case_to_index["zero"], dtype=int)
    for row in rows:
        case = classifier(row)
        grid[w2_index[float(row["w2"])], w1_index[float(row["w1"])]] = case_to_index[case]
    return grid


def case_from_signed_support(a1: float, a2: float, active1: bool, active2: bool, threshold: float = 1e-6) -> str:
    if not active1 and not active2:
        return "zero"
    if active1 and not active2:
        return "w1" if a1 >= -threshold else "negative"
    if active2 and not active1:
        return "w2" if a2 >= -threshold else "negative"
    if a1 >= -threshold and a2 >= -threshold:
        return "sum"
    if a1 <= threshold and a2 <= threshold:
        return "negative"
    return "subtract"


def classify_exact_bc(row: dict[str, str]) -> str:
    s1 = float(row["exact_bc_map_s1"])
    s2 = float(row["exact_bc_map_s2"])
    return case_from_signed_support(s1, s2, not math.isclose(s1, 0.0), not math.isclose(s2, 0.0))


def classify_bc_mf(row: dict[str, str]) -> str:
    m1 = float(row["bc_m1"])
    m2 = float(row["bc_m2"])
    return case_from_signed_support(float(row["bc_effective1"]), float(row["bc_effective2"]), m1 >= 0.5, m2 >= 0.5)


def classify_vg_mf(row: dict[str, str]) -> str:
    m1 = float(row["vg_m1"])
    m2 = float(row["vg_m2"])
    return case_from_signed_support(float(row["vg_effective1"]), float(row["vg_effective2"]), m1 >= 0.5, m2 >= 0.5)


def gamma_label(panel: dict[str, object]) -> str:
    return rf"$\gamma={panel['gamma_label']}$"


def delta_label(panel: dict[str, object]) -> str:
    delta = float(panel["delta"])
    if math.isclose(delta, 0.0, rel_tol=0.0, abs_tol=5e-4):
        return r"$\delta=0$"
    return rf"$\delta={delta:.3f}$"


def bc_state_value(data, w1: float, w2: float, gamma: float, delta: float, beta: float, state: tuple[float, float]) -> float:
    s1, s2 = state
    pred = float(w1) * s1 * data.X1 + float(w2) * s2 * data.X2
    energy = 0.5 * float(np.sum((data.y - pred) ** 2))
    activity = s1 * s1 + s2 * s2
    polarization = s1 + s2
    log_lik_norm = 0.5 * data.M * math.log(float(beta) / (2.0 * math.pi))
    return float(beta) * energy - log_lik_norm + float(gamma) * activity + float(delta) * polarization + 2.0 * log_z_bc(gamma, delta)


def vg_state_value(data, w1: float, w2: float, gamma: float, beta: float, z: tuple[float, float], signs: tuple[int, int]) -> float:
    z1, z2 = z
    sign1, sign2 = signs
    pred = float(w1) * sign1 * z1 * data.X1 + float(w2) * sign2 * z2 * data.X2
    energy = 0.5 * float(np.sum((data.y - pred) ** 2))
    activity = z1 + z2
    log_lik_norm = 0.5 * data.M * math.log(float(beta) / (2.0 * math.pi))
    return float(beta) * energy - log_lik_norm + float(gamma) * activity + 2.0 * log_z_vg(gamma)


def make_slice_rows(
    gamma_values: list[float],
    requested_pplus_values: list[float],
    pplus_values: list[float],
    lookup: dict[tuple[float, float], dict[str, object]],
) -> list[dict[str, object]]:
    neutral = nearest_available(0.5, pplus_values)
    rows: list[dict[str, object]] = [{"kind": "vg", "pplus": neutral, "label": "VG"}]
    for requested in requested_pplus_values:
        pplus = nearest_available(requested, pplus_values)
        panel = lookup[(gamma_values[0], pplus)]
        rows.append({"kind": "bc", "pplus": pplus, "label": "BC\n" + delta_label(panel)})
    return rows


def plot_slice_figure(args: argparse.Namespace, input_dir: Path, output_dir: Path) -> list[Path]:
    gamma_values, pplus_values, lookup = load_manifest(input_dir)
    requested_pplus = parse_float_list(args.slice_pplus_values)
    rows = make_slice_rows(gamma_values, requested_pplus, pplus_values, lookup)
    data = make_toy_data(seed=42, M=30)

    plt.rcParams.update(
        {
            "font.size": 14,
            "axes.titlesize": 16,
            "axes.labelsize": 15,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "legend.fontsize": 12,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(
        len(rows),
        len(gamma_values),
        figsize=(16.0, max(6.5, 2.15 * len(rows))),
        sharex=True,
        sharey=False,
        squeeze=False,
    )
    fig.subplots_adjust(left=0.14, right=0.995, top=0.90, bottom=0.18, wspace=0.20, hspace=0.20)

    for row_index, row_spec in enumerate(rows):
        for col_index, gamma in enumerate(gamma_values):
            panel = lookup[(gamma, float(row_spec["pplus"]))]
            path = panel_grid_path(panel, input_dir)
            w1_values, w2_values, _ = read_grid(path)
            w2 = float(w2_values[int(np.argmin(np.abs(w2_values - float(args.slice_w2))))])
            curves: dict[str, np.ndarray] = {}
            for case, bc_state, vg_z, vg_signs in SLICE_CASES:
                values = []
                for w1 in w1_values:
                    if row_spec["kind"] == "vg":
                        value = vg_state_value(data, float(w1), w2, gamma, float(panel["beta"]), vg_z, vg_signs)
                    else:
                        value = bc_state_value(
                            data,
                            float(w1),
                            w2,
                            gamma,
                            float(panel["delta"]),
                            float(panel["beta"]),
                            bc_state,
                        )
                    values.append(value)
                curves[case] = np.asarray(values, dtype=float)

            all_values = np.concatenate(list(curves.values()))
            baseline = float(np.nanmin(all_values))
            ax = axes[row_index, col_index]
            for case, values in curves.items():
                ax.plot(
                    w1_values,
                    values - baseline,
                    color=CASE_COLORS[case],
                    linewidth=2.2,
                    label=CASE_LABELS[case],
                )
            ax.set_ylim(-0.5, float(args.slice_window))
            ax.grid(True, color="0.88", linewidth=0.7)
            ax.set_axisbelow(True)
            if row_index == 0:
                ax.set_title(gamma_label(panel), pad=8)
            if col_index == 0:
                ax.set_ylabel(r"$\Delta F$", labelpad=8)
                ax.text(
                    -0.52,
                    0.5,
                    str(row_spec["label"]),
                    transform=ax.transAxes,
                    ha="right",
                    va="center",
                    fontsize=15,
                )
            if row_index == len(rows) - 1:
                ax.set_xlabel(r"$w_1$")
            ax.set_xlim(float(w1_values[0]), float(w1_values[-1]))

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.54, 0.045))
    stem = f"fig_toy_current_prior_slice_w2_{args.slice_w2:.2f}".replace(".", "p") + "_candidate_states_separate_axislabels_supp"
    png = next_available(output_dir / f"{stem}.png", args.allow_overwrite)
    pdf = png.with_suffix(".pdf")
    fig.savefig(png, dpi=args.dpi, facecolor="white")
    fig.savefig(pdf, facecolor="white")
    plt.close(fig)
    return [png, pdf]


def make_heatmap_rows(
    gamma_values: list[float],
    requested_pplus_values: list[float],
    pplus_values: list[float],
    lookup: dict[tuple[float, float], dict[str, object]],
) -> list[dict[str, object]]:
    neutral = nearest_available(0.5, pplus_values)
    neutral_panel = lookup[(gamma_values[0], neutral)]
    rows: list[dict[str, object]] = [
        {"kind": "vg", "pplus": neutral, "label": "VG", "classifier": classify_vg_mf},
        {"kind": "exact_bc", "pplus": neutral, "label": "Exact BC\n" + delta_label(neutral_panel), "classifier": classify_exact_bc},
    ]
    for requested in requested_pplus_values:
        pplus = nearest_available(requested, pplus_values)
        panel = lookup[(gamma_values[0], pplus)]
        rows.append({"kind": "bc", "pplus": pplus, "label": "BC\n" + delta_label(panel), "classifier": classify_bc_mf})
    return rows


def plot_heatmap_figure(args: argparse.Namespace, input_dir: Path, output_dir: Path) -> list[Path]:
    gamma_values, pplus_values, lookup = load_manifest(input_dir)
    requested_pplus = parse_float_list(args.heatmap_pplus_values)
    rows = make_heatmap_rows(gamma_values, requested_pplus, pplus_values, lookup)
    cmap = ListedColormap([CASE_COLORS[case] for case in CASE_ORDER])
    norm = BoundaryNorm(np.arange(len(CASE_ORDER) + 1) - 0.5, len(CASE_ORDER))

    plt.rcParams.update(
        {
            "font.size": 14,
            "axes.titlesize": 16,
            "axes.labelsize": 15,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "legend.fontsize": 12,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(
        len(rows),
        len(gamma_values),
        figsize=(16.0, max(7.0, 2.05 * len(rows))),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    fig.subplots_adjust(left=0.14, right=0.995, top=0.90, bottom=0.17, wspace=0.08, hspace=0.12)

    for row_index, row_spec in enumerate(rows):
        for col_index, gamma in enumerate(gamma_values):
            panel = lookup[(gamma, float(row_spec["pplus"]))]
            path = panel_grid_path(panel, input_dir)
            w1_values, w2_values, data_rows = read_grid(path)
            case_grid = rows_to_case_grid(data_rows, w1_values, w2_values, row_spec["classifier"])
            ax = axes[row_index, col_index]
            ax.imshow(
                case_grid,
                origin="lower",
                extent=(float(w1_values[0]), float(w1_values[-1]), float(w2_values[0]), float(w2_values[-1])),
                cmap=cmap,
                norm=norm,
                interpolation="nearest",
                aspect="equal",
            )
            if row_index == 0:
                ax.set_title(gamma_label(panel), pad=8)
            if col_index == 0:
                ax.set_ylabel(r"$w_2$", labelpad=8)
                ax.text(
                    -0.52,
                    0.5,
                    str(row_spec["label"]),
                    transform=ax.transAxes,
                    ha="right",
                    va="center",
                    fontsize=15,
                )
            if row_index == len(rows) - 1:
                ax.set_xlabel(r"$w_1$")
            ax.set_xlim(float(w1_values[0]), float(w1_values[-1]))
            ax.set_ylim(float(w2_values[0]), float(w2_values[-1]))
            ax.tick_params(length=3)

    handles = [
        plt.Line2D([0], [0], marker="s", linestyle="", markersize=10, markerfacecolor=CASE_COLORS[case], markeredgecolor="none")
        for case in CASE_ORDER
    ]
    labels = [CASE_LABELS[case] for case in CASE_ORDER]
    fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.54, 0.045))
    stem = "fig_toy_current_prior_minimizing_case_heatmap_separate_axislabels_supp"
    png = next_available(output_dir / f"{stem}.png", args.allow_overwrite)
    pdf = png.with_suffix(".pdf")
    fig.savefig(png, dpi=args.dpi, facecolor="white")
    fig.savefig(pdf, facecolor="white")
    plt.close(fig)
    return [png, pdf]


def main() -> None:
    args = parse_args()
    input_dir = args.input_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    written = []
    written.extend(plot_slice_figure(args, input_dir, output_dir))
    written.extend(plot_heatmap_figure(args, input_dir, output_dir))
    manifest = {
        "input_dir": str(input_dir),
        "outputs": [str(path) for path in written],
        "slice_w2_requested": args.slice_w2,
        "slice_pplus_values": args.slice_pplus_values,
        "heatmap_pplus_values": args.heatmap_pplus_values,
        "case_order": CASE_ORDER,
    }
    manifest_path = next_available(output_dir / "fig_toy_current_prior_supplemental_mechanism_manifest.json", args.allow_overwrite)
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")
    for path in written:
        print(f"wrote {path}")
    print(f"wrote {manifest_path}")


if __name__ == "__main__":
    main()
