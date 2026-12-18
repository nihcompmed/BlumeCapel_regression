#!/usr/bin/env python3
"""Run one matched fixed-beta grid or slice for Task 002."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import scipy

from blumecapel.toy_matched_core import (
    BRANCHES,
    bc_branch_label,
    branch_minima,
    exact_bc_stats,
    make_toy_data,
    matched_vg_gamma,
    profile_vg,
    solve_bc,
    vg_alignment_constant,
    vg_branch_label,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--mode", choices=("grid", "slice"), required=True)
    parser.add_argument("--gamma-bc", type=float, required=True)
    parser.add_argument("--beta", type=float, default=4.0)
    parser.add_argument("--starts", type=int, default=12)
    parser.add_argument("--maxiter", type=int, default=750)
    parser.add_argument("--seed", type=int, default=260722002)
    parser.add_argument("--grid-size", type=int, default=51)
    parser.add_argument("--w-min", type=float, default=0.5)
    parser.add_argument("--w-max", type=float, default=4.5)
    parser.add_argument("--slice-points", type=int, default=401)
    parser.add_argument("--w1-min", type=float, default=0.5)
    parser.add_argument("--w1-max", type=float, default=4.5)
    parser.add_argument("--w2-fixed", type=float, default=4.2)
    parser.add_argument("--task-dir", type=Path, required=True)
    return parser.parse_args()


def workload_points(args):
    if args.mode == "grid":
        values = np.linspace(args.w_min, args.w_max, args.grid_size)
        return [(float(w1), float(w2)) for w2 in values for w1 in values]
    values = np.linspace(args.w1_min, args.w1_max, args.slice_points)
    return [(float(w1), float(args.w2_fixed)) for w1 in values]


def put_branch_values(row, prefix, minima, offset=0.0):
    for branch in BRANCHES:
        candidate = minima.get(branch)
        row[f"{prefix}_{branch}_value"] = (
            float(candidate["value"]) + float(offset)
            if candidate is not None else float("nan")
        )


def main():
    args = parse_args()
    started = time.perf_counter()
    data = make_toy_data(seed=42, M=30)
    points = workload_points(args)
    gamma_vg = matched_vg_gamma(args.gamma_bc)
    alignment = vg_alignment_constant(args.gamma_bc)

    rows = []
    bc_failures = 0
    vg_failures = 0
    for point_index, (w1, w2) in enumerate(points):
        point_seed = int(args.seed) + 100003 * point_index
        exact_bc = exact_bc_stats(data, w1, w2, args.gamma_bc, args.beta)
        bc_solutions = solve_bc(
            data, w1, w2, args.gamma_bc, args.beta, args.starts,
            seed=point_seed, maxiter=args.maxiter,
        )
        bc_best = bc_solutions[0]
        bc_minima = branch_minima(bc_solutions, bc_branch_label)
        bc_failures += int(not bc_best["success"] and
                           bc_best["projected_grad_inf"] > 1e-5)

        vg = profile_vg(
            data, w1, w2, gamma_vg, args.beta, args.starts,
            seed=point_seed + 700001, maxiter=args.maxiter,
        )
        vg_best = vg["mf_best"]
        vg_minima = branch_minima(vg["mf_candidates"], vg_branch_label)
        vg_failures += int(not vg_best["success"] and
                           vg_best["projected_grad_inf"] > 1e-5)

        m1, m2, p1, p2 = bc_best["params"]
        vg_m1, vg_m2 = vg_best["params"]
        exact_vg = vg["exact_best"]
        vg_aligned_value = float(vg_best["value"]) + alignment
        exact_vg_aligned = float(exact_vg["nll"]) + alignment
        row = {
            "tag": args.tag,
            "mode": args.mode,
            "point_index": point_index,
            "gamma_bc": args.gamma_bc,
            "gamma_vg_matched": gamma_vg,
            "vg_alignment_constant": alignment,
            "beta": args.beta,
            "w1": w1,
            "w2": w2,
            "exact_bc_nll": exact_bc["nll"],
            "exact_bc_mean_s1": exact_bc["mean_s1"],
            "exact_bc_mean_s2": exact_bc["mean_s2"],
            "exact_bc_activity1": exact_bc["activity1"],
            "exact_bc_activity2": exact_bc["activity2"],
            "exact_bc_map_s1": exact_bc["map_s1"],
            "exact_bc_map_s2": exact_bc["map_s2"],
            "bc_mf_value": bc_best["value"],
            "bc_gap": bc_best["value"] - exact_bc["nll"],
            "bc_success": int(bc_best["success"]),
            "bc_projected_grad_inf": bc_best["projected_grad_inf"],
            "bc_n_distinct": len(bc_solutions),
            "bc_m1": m1,
            "bc_m2": m2,
            "bc_p1": p1,
            "bc_p2": p2,
            "bc_effective1": w1 * m1 * (2.0 * p1 - 1.0),
            "bc_effective2": w2 * m2 * (2.0 * p2 - 1.0),
            "bc_branch": bc_branch_label(bc_best["params"]),
            "exact_vg_raw_nll": exact_vg["nll"],
            "exact_vg_aligned_nll": exact_vg_aligned,
            "exact_vg_activity1": exact_vg["activity1"],
            "exact_vg_activity2": exact_vg["activity2"],
            "exact_vg_sign1": exact_vg["sign1"],
            "exact_vg_sign2": exact_vg["sign2"],
            "vg_mf_raw_value": vg_best["value"],
            "vg_mf_aligned_value": vg_aligned_value,
            "vg_gap": vg_best["value"] - exact_vg["nll"],
            "bc_minus_aligned_vg_mf": bc_best["value"] - vg_aligned_value,
            "vg_success": int(vg_best["success"]),
            "vg_projected_grad_inf": vg_best["projected_grad_inf"],
            "vg_m1": vg_m1,
            "vg_m2": vg_m2,
            "vg_sign1": vg_best["sign1"],
            "vg_sign2": vg_best["sign2"],
            "vg_effective1": w1 * vg_m1 * vg_best["sign1"],
            "vg_effective2": w2 * vg_m2 * vg_best["sign2"],
            "vg_branch": vg_branch_label(vg_best["params"]),
        }
        put_branch_values(row, "bc_branch", bc_minima)
        put_branch_values(row, "vg_aligned_branch", vg_minima, alignment)
        rows.append(row)

    result_root = args.task_dir / "results"
    data_dir = result_root / "data"
    summary_dir = result_root / "summaries"
    data_dir.mkdir(parents=True, exist_ok=True)
    summary_dir.mkdir(parents=True, exist_ok=True)
    output_path = data_dir / f"{args.tag}.csv.gz"
    with gzip.open(output_path, "wt", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    elapsed = time.perf_counter() - started
    bc_gaps = np.asarray([row["bc_gap"] for row in rows])
    vg_gaps = np.asarray([row["vg_gap"] for row in rows])
    deltas = np.asarray([row["bc_minus_aligned_vg_mf"] for row in rows])
    mismatch_count = sum(row["bc_branch"] != row["vg_branch"] for row in rows)
    summary = {
        "status": "complete",
        "tag": args.tag,
        "mode": args.mode,
        "gamma_bc": args.gamma_bc,
        "gamma_vg_matched": gamma_vg,
        "vg_alignment_constant": alignment,
        "beta": args.beta,
        "starts": args.starts,
        "maxiter": args.maxiter,
        "n_points": len(rows),
        "elapsed_seconds": elapsed,
        "seconds_per_point": elapsed / len(rows),
        "bc_numerical_failure_count": bc_failures,
        "vg_numerical_failure_count": vg_failures,
        "bc_gap_violation_count_tol_1e_7": int(np.sum(bc_gaps < -1e-7)),
        "vg_gap_violation_count_tol_1e_7": int(np.sum(vg_gaps < -1e-7)),
        "bc_min_gap": float(np.min(bc_gaps)),
        "vg_min_gap": float(np.min(vg_gaps)),
        "bc_vg_branch_mismatch_count": int(mismatch_count),
        "bc_vg_branch_mismatch_fraction": float(mismatch_count / len(rows)),
        "bc_minus_aligned_vg_mf_min": float(np.min(deltas)),
        "bc_minus_aligned_vg_mf_max": float(np.max(deltas)),
        "toy_seed": data.seed,
        "M": data.M,
        "response_noise_sd": data.response_noise_sd,
        "known_true_beta": 1.0 / data.response_noise_sd ** 2,
        "realized_x_correlation": float(np.corrcoef(data.X1, data.X2)[0, 1]),
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "hostname": platform.node(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
        "output_csv_gz": str(output_path),
    }
    summary_path = summary_dir / f"{args.tag}.json"
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
        handle.write("\n")

    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    if summary["bc_gap_violation_count_tol_1e_7"]:
        raise RuntimeError("BC variational-bound audit failed")
    if summary["vg_gap_violation_count_tol_1e_7"]:
        raise RuntimeError("VG variational-bound audit failed")
    if bc_failures or vg_failures:
        raise RuntimeError("numerical KKT audit failed")


if __name__ == "__main__":
    main()
