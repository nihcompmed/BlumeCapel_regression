#!/usr/bin/env python3
"""Recompute and plot the two-feature kink slice under the current prior.

Purpose
-------
This script replaces the old ``toy_kink_three_panel_beta4.png`` figure, whose
``gamma=10`` label came from the pre-reparameterization convention.  The new
figure uses the current manuscript prior

    P(s_i | gamma, delta)
      = exp(-gamma * s_i^2 - delta * s_i)
        / (1 + 2 * exp(-gamma) * cosh(delta)),

with gamma=10, delta=0, beta=4, toy seed 42, and the horizontal slice w2=4.2.

It recomputes both a broad slice for the overview panel and a high-resolution
slice near the branch crossing.  Outputs are written without overwriting the
old figure:

    Newest overleaf manuscript/plots/toy_kink_three_panel_beta4_currentgamma10.png
    Newest overleaf manuscript/plots/toy_kink_three_panel_beta4_currentgamma10.pdf

Run locally from /Users/duanx3/Documents/VarGarrote:

    /opt/anaconda3/bin/python plotfigures/plot_toy_kink_three_panel_currentgamma10.py --workers 6
"""

from __future__ import annotations

import argparse
import csv
import gzip
import importlib.util
import json
import math
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = ROOT / "Biowulfmirror" / "biowulf_vg2bc_upload" / "scripts" / "compute_toy_current_prior_landscapes.py"
MPLCONFIG_DIR = ROOT / "plotfigures" / ".matplotlib"
MPLCONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIG_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_toy_module() -> Any:
    spec = importlib.util.spec_from_file_location("toy_current_prior", SCRIPT_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import {SCRIPT_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


toy = load_toy_module()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gamma", type=float, default=10.0)
    parser.add_argument("--delta", type=float, default=0.0)
    parser.add_argument("--beta", type=float, default=4.0)
    parser.add_argument("--w2", type=float, default=4.2)
    parser.add_argument("--toy-seed", type=int, default=42)
    parser.add_argument("--broad-min", type=float, default=0.5)
    parser.add_argument("--broad-max", type=float, default=4.5)
    parser.add_argument("--broad-points", type=int, default=401)
    parser.add_argument("--fine-min", type=float, default=1.98)
    parser.add_argument("--fine-max", type=float, default=2.12)
    parser.add_argument("--fine-points", type=int, default=1201)
    parser.add_argument("--broad-starts", type=int, default=12)
    parser.add_argument("--fine-starts", type=int, default=24)
    parser.add_argument("--maxiter", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--output-stem", default="toy_kink_three_panel_beta4_currentgamma10")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "Newest overleaf manuscript" / "plots",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=ROOT / "Biowulfmirror" / "biowulf_vg2bc_upload" / "results" / "toy_current_prior_kink_slice",
    )
    return parser.parse_args()


def branch_minima(candidates: list[dict[str, Any]], label_function) -> dict[str, dict[str, Any]]:
    answer: dict[str, dict[str, Any]] = {}
    for candidate in candidates:
        branch = label_function(np.asarray(candidate["params"], dtype=float))
        if branch not in answer or float(candidate["value"]) < float(answer[branch]["value"]):
            answer[branch] = candidate
    return answer


def branch_value(minima: dict[str, dict[str, Any]], branch: str, alignment: float = 0.0) -> float:
    candidate = minima.get(branch)
    if candidate is None:
        return float("nan")
    return float(candidate["value"]) + float(alignment)


def compute_point(payload: dict[str, Any]) -> dict[str, Any]:
    data = toy.make_toy_data(seed=int(payload["toy_seed"]), M=30)
    w1 = float(payload["w1"])
    w2 = float(payload["w2"])
    gamma = float(payload["gamma"])
    delta = float(payload["delta"])
    beta = float(payload["beta"])
    starts = int(payload["starts"])
    maxiter = int(payload["maxiter"])
    seed = int(payload["seed"])
    alignment = 2.0 * (toy.log_z_bc(gamma, delta) - toy.log_z_vg(gamma))

    exact = toy.exact_bc_stats(data, w1, w2, gamma, delta, beta)
    bc_solutions = toy.solve_bc(data, w1, w2, gamma, delta, beta, starts, seed=seed, maxiter=maxiter)
    bc_best = bc_solutions[0]
    bc_minima = branch_minima(bc_solutions, toy.bc_branch_label)

    vg = toy.profile_vg(data, w1, w2, gamma, beta, starts, seed=seed + 700001, maxiter=maxiter)
    vg_best = vg["mf_best"]
    vg_minima = branch_minima(vg["mf_candidates"], toy.vg_branch_label)

    bc_m1, bc_m2, bc_p1, bc_p2 = np.asarray(bc_best["params"], dtype=float)
    vg_m1, vg_m2 = np.asarray(vg_best["params"], dtype=float)
    return {
        "w1": w1,
        "w2": w2,
        "gamma": gamma,
        "delta": delta,
        "beta": beta,
        "exact_nll": float(exact["nll"]),
        "exact_activity2": float(exact["activity2"]),
        "bc_value": float(bc_best["value"]),
        "bc_branch": toy.bc_branch_label(np.asarray(bc_best["params"], dtype=float)),
        "bc_m1": float(bc_m1),
        "bc_m2": float(bc_m2),
        "bc_p1": float(bc_p1),
        "bc_p2": float(bc_p2),
        "bc_projected_grad_inf": float(bc_best["projected_grad_inf"]),
        "bc_both_value": branch_value(bc_minima, "both"),
        "bc_feature1_value": branch_value(bc_minima, "feature1"),
        "vg_value_aligned": float(vg_best["value"]) + alignment,
        "vg_branch": toy.vg_branch_label(np.asarray(vg_best["params"], dtype=float)),
        "vg_m1": float(vg_m1),
        "vg_m2": float(vg_m2),
        "vg_projected_grad_inf": float(vg_best["projected_grad_inf"]),
        "vg_both_value_aligned": branch_value(vg_minima, "both", alignment),
        "vg_feature1_value_aligned": branch_value(vg_minima, "feature1", alignment),
        "bc_minus_vg_aligned": float(bc_best["value"]) - (float(vg_best["value"]) + alignment),
    }


def compute_slice(
    *,
    x_values: np.ndarray,
    gamma: float,
    delta: float,
    beta: float,
    w2: float,
    toy_seed: int,
    starts: int,
    maxiter: int,
    base_seed: int,
    workers: int,
    label: str,
) -> list[dict[str, Any]]:
    payloads = [
        {
            "w1": float(w1),
            "w2": float(w2),
            "gamma": float(gamma),
            "delta": float(delta),
            "beta": float(beta),
            "toy_seed": int(toy_seed),
            "starts": int(starts),
            "maxiter": int(maxiter),
            "seed": int(base_seed) + 100003 * index,
        }
        for index, w1 in enumerate(x_values)
    ]
    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    if workers <= 1:
        for index, payload in enumerate(payloads, start=1):
            rows.append(compute_point(payload))
            if index % 50 == 0 or index == len(payloads):
                print(f"{label}: processed {index}/{len(payloads)}")
    else:
        with ProcessPoolExecutor(max_workers=int(workers)) as pool:
            futures = [pool.submit(compute_point, payload) for payload in payloads]
            for index, future in enumerate(as_completed(futures), start=1):
                rows.append(future.result())
                if index % 50 == 0 or index == len(futures):
                    print(f"{label}: processed {index}/{len(futures)}")
    rows.sort(key=lambda row: float(row["w1"]))
    print(f"{label}: elapsed {time.perf_counter() - started:.1f}s")
    return rows


def rows_to_arrays(rows: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    keys = rows[0].keys()
    arrays: dict[str, np.ndarray] = {}
    for key in keys:
        try:
            arrays[key] = np.asarray([float(row[key]) for row in rows], dtype=float)
        except (TypeError, ValueError):
            continue
    return arrays


def crossing_location(fine: dict[str, np.ndarray]) -> tuple[float, tuple[float, float]]:
    diff = fine["bc_both_value"] - fine["bc_feature1_value"]
    x = fine["w1"]
    valid = np.isfinite(diff)
    candidates = np.where(valid[:-1] & valid[1:] & (np.signbit(diff[:-1]) != np.signbit(diff[1:])))[0]
    if len(candidates):
        idx = int(candidates[np.argmin(np.abs(diff[candidates]))])
        x0, x1 = float(x[idx]), float(x[idx + 1])
        y0, y1 = float(diff[idx]), float(diff[idx + 1])
        if y1 != y0:
            root = x0 - y0 * (x1 - x0) / (y1 - y0)
        else:
            root = 0.5 * (x0 + x1)
        return float(root), (x0, x1)
    idx = int(np.nanargmin(np.abs(diff)))
    lo = max(0, idx - 1)
    hi = min(len(x) - 1, idx + 1)
    return float(x[idx]), (float(x[lo]), float(x[hi]))


def exact_local_maximum(fine: dict[str, np.ndarray], center: float, half_width: float = 0.012) -> float:
    x = fine["w1"]
    y = fine["exact_nll"]
    mask = (x >= center - half_width) & (x <= center + half_width)
    if not np.any(mask):
        return float(x[int(np.argmax(y))])
    local_indices = np.where(mask)[0]
    idx = int(local_indices[np.argmax(y[mask])])
    return float(x[idx])


def plot_figure(
    broad_rows: list[dict[str, Any]],
    fine_rows: list[dict[str, Any]],
    args: argparse.Namespace,
) -> tuple[Path, Path]:
    broad = rows_to_arrays(broad_rows)
    fine = rows_to_arrays(fine_rows)
    crossing_x, crossing_interval = crossing_location(fine)
    exact_max_x = exact_local_maximum(fine, crossing_x)

    plt.rcParams.update(
        {
            "font.size": 12,
            "axes.titlesize": 13,
            "axes.labelsize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 11,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig = plt.figure(figsize=(10.2, 6.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], hspace=0.45, wspace=0.36)
    ax_a = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[1, 1])

    blue = "#0072B2"
    orange = "#D55E00"
    gray = "0.55"

    ax_a.plot(broad["w1"], broad["exact_nll"], color=blue, lw=1.8, label="exact negative log marginal")
    ax_a.plot(broad["w1"], broad["bc_value"], color=orange, lw=1.8, label="BC and VG free-energy envelope")
    ax_a.axvline(crossing_x, color="0.4", lw=0.8, ls="--", dashes=(2, 2))
    ax_a.set_xlim(float(args.broad_min), float(args.broad_max))
    ax_a.set_xlabel(r"$w_1$")
    ax_a.set_ylabel(r"$F$")
    ax_a.grid(True, color="0.90", lw=0.6)
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.5, 1.22), ncol=2, frameon=False)

    ax_b.plot(fine["w1"], fine["bc_both_value"], color=gray, lw=1.2, ls="--", label="two-feature branch")
    ax_b.plot(fine["w1"], fine["bc_feature1_value"], color="0.72", lw=1.2, ls="--", label="feature-1-only branch")
    ax_b.plot(fine["w1"], fine["exact_nll"], color=blue, lw=1.2, ls="--", label="exact maximum")
    ax_b.axvline(exact_max_x, color=blue, lw=0.9, ls="--", dashes=(2, 2))
    ax_b.axvline(crossing_x, color=orange, lw=0.9, ls="--", dashes=(2, 2), label="BC/VG crossing")
    ax_b.axvspan(crossing_interval[0], crossing_interval[1], color=orange, alpha=0.12)
    zoom_left = crossing_x - 0.0035
    zoom_right = crossing_x + 0.0035
    ax_b.set_xlim(zoom_left, zoom_right)
    zoom_mask = (fine["w1"] >= zoom_left) & (fine["w1"] <= zoom_right)
    branch_values = np.concatenate(
        [
            fine["bc_both_value"][zoom_mask],
            fine["bc_feature1_value"][zoom_mask],
            fine["exact_nll"][zoom_mask],
        ]
    )
    branch_values = branch_values[np.isfinite(branch_values)]
    branch_min = float(np.min(branch_values))
    branch_max = float(np.max(branch_values))
    pad = max(0.04, 0.08 * (branch_max - branch_min))
    ax_b.set_ylim(branch_min - pad, branch_max + pad)
    ax_b.set_xlabel(r"$w_1$")
    ax_b.set_ylabel(r"$F$")
    ax_b.grid(True, color="0.90", lw=0.6)
    ax_b.legend(
        loc="lower left",
        bbox_to_anchor=(0.0, 1.04),
        ncol=2,
        frameon=False,
        handlelength=1.7,
        columnspacing=0.8,
        fontsize=10,
    )

    ax_c.plot(fine["w1"], fine["exact_activity2"], color=blue, lw=1.8, label="exact activity")
    left = fine["w1"] <= crossing_interval[0]
    right = fine["w1"] >= crossing_interval[1]
    ax_c.plot(fine["w1"][left], fine["bc_m2"][left], color=orange, lw=2.0, label="BC/VG activity")
    ax_c.plot(fine["w1"][right], fine["bc_m2"][right], color=orange, lw=2.0)
    if np.any(left):
        ax_c.plot(fine["w1"][left][-1], fine["bc_m2"][left][-1], marker="o", ms=4, mfc="white", mec=orange, color=orange)
    if np.any(right):
        ax_c.plot(fine["w1"][right][0], fine["bc_m2"][right][0], marker="o", ms=4, mfc="white", mec=orange, color=orange)
    ax_c.axvline(crossing_x, color=orange, lw=0.9, ls="--", dashes=(2, 2))
    ax_c.axvspan(crossing_interval[0], crossing_interval[1], color=orange, alpha=0.12)
    ax_c.set_xlim(zoom_left, zoom_right)
    ax_c.set_ylim(-0.04, 1.04)
    ax_c.set_xlabel(r"$w_1$")
    ax_c.set_ylabel("feature-2 activity")
    ax_c.grid(True, color="0.90", lw=0.6)
    ax_c.legend(loc="upper center", bbox_to_anchor=(0.5, 1.23), ncol=2, frameon=False)

    for label, ax in zip(("A", "B", "C"), (ax_a, ax_b, ax_c)):
        ax.text(-0.065, 1.02, label, transform=ax.transAxes, fontsize=16, fontweight="bold")
        ax.set_axisbelow(True)

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    png = output_dir / f"{args.output_stem}.png"
    pdf = output_dir / f"{args.output_stem}.pdf"
    fig.savefig(png, dpi=int(args.dpi), bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    return png, pdf


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def read_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with gzip.open(path, "rt", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows.append(dict(row))
    return rows


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    broad_x = np.linspace(float(args.broad_min), float(args.broad_max), int(args.broad_points))
    fine_x = np.linspace(float(args.fine_min), float(args.fine_max), int(args.fine_points))
    data_dir = args.data_dir.expanduser().resolve()
    broad_path = data_dir / f"{args.output_stem}_broad.csv.gz"
    fine_path = data_dir / f"{args.output_stem}_fine.csv.gz"

    if broad_path.exists() and fine_path.exists():
        print(f"reusing {broad_path}")
        print(f"reusing {fine_path}")
        broad_rows = read_rows(broad_path)
        fine_rows = read_rows(fine_path)
    else:
        broad_rows = compute_slice(
            x_values=broad_x,
            gamma=args.gamma,
            delta=args.delta,
            beta=args.beta,
            w2=args.w2,
            toy_seed=args.toy_seed,
            starts=args.broad_starts,
            maxiter=args.maxiter,
            base_seed=261007310,
            workers=args.workers,
            label="broad",
        )
        fine_rows = compute_slice(
            x_values=fine_x,
            gamma=args.gamma,
            delta=args.delta,
            beta=args.beta,
            w2=args.w2,
            toy_seed=args.toy_seed,
            starts=args.fine_starts,
            maxiter=args.maxiter,
            base_seed=261007410,
            workers=args.workers,
            label="fine",
        )
        write_rows(broad_path, broad_rows)
        write_rows(fine_path, fine_rows)

    png, pdf = plot_figure(broad_rows, fine_rows, args)

    fine = rows_to_arrays(fine_rows)
    crossing_x, crossing_interval = crossing_location(fine)
    summary = {
        "purpose": "current-prior recomputation of the two-feature kink figure",
        "prior": "P(s_i|gamma,delta)=exp(-gamma*s_i^2-delta*s_i)/(1+2*exp(-gamma)*cosh(delta))",
        "gamma_values_are_current_manuscript_gamma": True,
        "gamma": float(args.gamma),
        "delta": float(args.delta),
        "beta": float(args.beta),
        "w2": float(args.w2),
        "toy_seed": int(args.toy_seed),
        "broad_points": int(args.broad_points),
        "fine_points": int(args.fine_points),
        "broad_starts": int(args.broad_starts),
        "fine_starts": int(args.fine_starts),
        "crossing_x": crossing_x,
        "crossing_interval": list(crossing_interval),
        "max_abs_bc_minus_vg_aligned_fine": float(np.max(np.abs(fine["bc_minus_vg_aligned"]))),
        "outputs": [str(png), str(pdf)],
        "elapsed_seconds": time.perf_counter() - started,
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "command": " ".join(sys.argv),
    }
    data_dir.mkdir(parents=True, exist_ok=True)
    summary_path = data_dir / f"{args.output_stem}_summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
        handle.write("\n")

    print(json.dumps(summary, indent=2, sort_keys=True))
    print(f"wrote {png}")
    print(f"wrote {pdf}")
    print(f"wrote {summary_path}")


if __name__ == "__main__":
    main()
