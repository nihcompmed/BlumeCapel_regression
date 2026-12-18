#!/usr/bin/env python3
"""Plot current-prior observed-grid horizontal slices.

This is the current-prior analogue of the old Task005 slice figure: one
observed ``w2`` row is extracted from the recomputed landscape grids, and the
stored exact BC, VG, and BC mean-field objective curves are overlaid as
functions of ``w1``.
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
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "Biowulfmirror" / "biowulf_vg2bc_upload" / "figures"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--gamma", default="ln2")
    parser.add_argument("--w2", type=float, default=0.98)
    parser.add_argument("--window", type=float, default=25.0)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--allow-overwrite", action="store_true")
    return parser.parse_args()


def parse_gamma_token(text: str) -> float:
    token = text.strip().lower().replace(" ", "")
    if token in {"ln2", "log2", "log(2)", "ln(2)"}:
        return float(math.log(2.0))
    return float(text)


def gamma_sort_key(gamma: float) -> tuple[int, float]:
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


def next_available(path: Path, allow_overwrite: bool) -> Path:
    if allow_overwrite or not path.exists():
        return path
    for index in range(2, 1000):
        candidate = path.with_name(f"{path.stem}_v{index}{path.suffix}")
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"Could not find available output filename for {path}")


def float_tag(value: float, prefix: str = "") -> str:
    if math.isclose(value, math.log(2.0), rel_tol=0.0, abs_tol=1e-10):
        return f"{prefix}ln2"
    if math.isclose(value, round(value), rel_tol=0.0, abs_tol=1e-12):
        integer = int(round(value))
        body = f"m{abs(integer)}" if integer < 0 else str(integer)
    else:
        body = f"{value:.6g}".replace("-", "m").replace(".", "p")
    return f"{prefix}{body}"


def load_manifest(input_dir: Path) -> tuple[list[float], list[float], dict[tuple[float, float], dict[str, object]]]:
    manifest_path = input_dir / "toy_current_prior_landscapes_manifest.json"
    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    panels = manifest["panels"]
    gamma_values = sorted({float(panel["gamma"]) for panel in panels}, key=gamma_sort_key)
    pplus_values = sorted({float(panel["pplus"]) for panel in panels}, key=pplus_sort_key)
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


def read_slice(path: Path, value_column: str, requested_w2: float) -> tuple[np.ndarray, np.ndarray, float]:
    rows: list[tuple[float, float, float]] = []
    with gzip.open(path, "rt", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"w1", "w2", value_column}
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path} missing columns: {sorted(missing)}")
        for row in reader:
            rows.append((float(row["w1"]), float(row["w2"]), float(row[value_column])))
    w2_values = sorted({row[1] for row in rows})
    observed_w2 = min(w2_values, key=lambda value: abs(value - requested_w2))
    selected = sorted((w1, value) for w1, w2, value in rows if math.isclose(w2, observed_w2, rel_tol=0.0, abs_tol=1e-12))
    if not selected:
        raise ValueError(f"No rows found for observed w2={observed_w2:g} in {path}")
    return (
        np.asarray([item[0] for item in selected], dtype=float),
        np.asarray([item[1] for item in selected], dtype=float),
        float(observed_w2),
    )


def delta_text(panel: dict[str, object]) -> str:
    delta = float(panel["delta"])
    if math.isclose(delta, 0.0, rel_tol=0.0, abs_tol=5e-4):
        return "0"
    return f"{delta:.3f}"


def plot_figure(args: argparse.Namespace) -> list[Path]:
    input_dir = args.input_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    gamma_values, pplus_values, lookup = load_manifest(input_dir)
    gamma = nearest_available(parse_gamma_token(args.gamma), gamma_values)
    neutral = nearest_available(0.5, pplus_values)

    curves: list[dict[str, object]] = []
    neutral_panel = lookup[(gamma, neutral)]
    neutral_path = panel_grid_path(neutral_panel, input_dir)
    w1, values, observed_w2 = read_slice(neutral_path, "exact_bc_nll", args.w2)
    curves.append(
        {
            "label": r"Exact BC ($\delta=0$)",
            "w1": w1,
            "values": values,
            "color": "black",
            "linestyle": "-",
            "linewidth": 2.6,
        }
    )
    w1, values, observed_w2 = read_slice(neutral_path, "vg_mf_aligned_value", args.w2)
    curves.append(
        {
            "label": "VG",
            "w1": w1,
            "values": values,
            "color": "#D55E00",
            "linestyle": "--",
            "linewidth": 2.4,
        }
    )

    bc_colors = plt.get_cmap("viridis")(np.linspace(0.08, 0.90, len(pplus_values)))
    for color, pplus in zip(bc_colors, pplus_values):
        panel = lookup[(gamma, pplus)]
        path = panel_grid_path(panel, input_dir)
        w1, values, observed_w2 = read_slice(path, "bc_mf_value", args.w2)
        is_neutral = math.isclose(pplus, neutral, rel_tol=0.0, abs_tol=1e-12)
        curves.append(
            {
                "label": rf"BC: $\delta={delta_text(panel)}$",
                "w1": w1,
                "values": values,
                "color": color,
                "linestyle": ":" if is_neutral else "-",
                "linewidth": 2.4 if is_neutral else 2.0,
            }
        )

    plt.rcParams.update(
        {
            "font.size": 14,
            "axes.titlesize": 16,
            "axes.labelsize": 15,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "legend.fontsize": 11,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(14.6, 6.2), sharex=True)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.94, bottom=0.28, wspace=0.20)

    global_min = min(float(np.min(curve["values"])) for curve in curves)
    for curve in curves:
        x = curve["w1"]
        y = curve["values"]
        style = {
            "color": curve["color"],
            "linestyle": curve["linestyle"],
            "linewidth": curve["linewidth"],
            "label": curve["label"],
        }
        axes[0].plot(x, y, **style)
        axes[1].plot(x, y - float(np.min(y)), **style)

    for ax in axes:
        ax.set_xlim(float(curves[0]["w1"][0]), float(curves[0]["w1"][-1]))
        ax.set_xlabel(r"$w_1$")
        ax.grid(True, color="0.90", linewidth=0.7)
        ax.set_axisbelow(True)
    axes[0].set_ylabel(rf"$F(w_1,w_2={observed_w2:.2f})$")
    axes[1].set_ylabel(rf"$F(w_1,w_2={observed_w2:.2f})-\min_{{w_1}}F$")
    if args.window > 0.0:
        axes[0].set_ylim(global_min - 0.5, global_min + float(args.window))
        axes[1].set_ylim(-0.1, float(args.window))

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.52, 0.035),
        ncol=3,
        frameon=False,
        columnspacing=2.0,
        handlelength=3.0,
    )

    stem = f"fig_toy_current_prior_slice_overlay_{float_tag(gamma, 'g')}_w2_{observed_w2:.2f}".replace(".", "p")
    png = next_available(output_dir / f"{stem}.png", args.allow_overwrite)
    pdf = png.with_suffix(".pdf")
    fig.savefig(png, dpi=args.dpi, facecolor="white")
    fig.savefig(pdf, facecolor="white")
    plt.close(fig)

    manifest = {
        "input_dir": str(input_dir),
        "gamma": gamma,
        "gamma_requested": args.gamma,
        "pplus_values": pplus_values,
        "w2_requested": args.w2,
        "w2_observed": observed_w2,
        "outputs": [str(png), str(pdf)],
    }
    manifest_path = png.with_name(f"{png.stem}_manifest.json")
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return [png, pdf, manifest_path]


def main() -> None:
    for path in plot_figure(parse_args()):
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
