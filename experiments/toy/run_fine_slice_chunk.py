#!/usr/bin/env python3
"""Compute one interleaved chunk of the final high-resolution gamma=10 slice."""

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

from _slice_core import (
    CORE_SHA256,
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
    parser.add_argument("--task-dir", type=Path, required=True)
    parser.add_argument("--chunk-index", type=int, required=True)
    parser.add_argument("--n-chunks", type=int, default=4)
    parser.add_argument("--n-points", type=int, default=1201)
    parser.add_argument("--w1-min", type=float, default=1.98)
    parser.add_argument("--w1-max", type=float, default=2.12)
    parser.add_argument("--w2", type=float, default=4.2)
    parser.add_argument("--gamma-bc", type=float, default=10.0)
    parser.add_argument("--beta", type=float, default=4.0)
    parser.add_argument("--starts", type=int, default=24)
    parser.add_argument("--maxiter", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=260722003)
    return parser.parse_args()


def branch_value(minima, branch):
    candidate = minima.get(branch)
    return float(candidate["value"]) if candidate is not None else float("nan")


def main():
    args = parse_args()
    if not 0 <= args.chunk_index < args.n_chunks:
        raise ValueError("chunk-index must satisfy 0 <= index < n-chunks")
    started = time.perf_counter()
    data = make_toy_data(seed=42, M=30)
    gamma_vg = matched_vg_gamma(args.gamma_bc)
    alignment = vg_alignment_constant(args.gamma_bc)
    full_grid = np.linspace(args.w1_min, args.w1_max, args.n_points)
    indices = list(range(args.chunk_index, args.n_points, args.n_chunks))

    rows = []
    bc_failures = 0
    vg_failures = 0
    for global_index in indices:
        w1 = float(full_grid[global_index])
        point_seed = int(args.seed) + 100003 * global_index
        exact = exact_bc_stats(data, w1, args.w2, args.gamma_bc, args.beta)
        bc_solutions = solve_bc(
            data, w1, args.w2, args.gamma_bc, args.beta, args.starts,
            seed=point_seed, maxiter=args.maxiter,
        )
        bc_best = bc_solutions[0]
        bc_minima = branch_minima(bc_solutions, bc_branch_label)
        bc_failures += int(
            not bc_best["success"] and bc_best["projected_grad_inf"] > 1e-5
        )

        vg = profile_vg(
            data, w1, args.w2, gamma_vg, args.beta, args.starts,
            seed=point_seed + 700001, maxiter=args.maxiter,
        )
        vg_best = vg["mf_best"]
        vg_minima = branch_minima(vg["mf_candidates"], vg_branch_label)
        vg_failures += int(
            not vg_best["success"] and vg_best["projected_grad_inf"] > 1e-5
        )
        m1, m2, p1, p2 = bc_best["params"]
        vg_m1, vg_m2 = vg_best["params"]
        rows.append({
            "global_index": global_index,
            "w1": w1,
            "w2": args.w2,
            "gamma_bc": args.gamma_bc,
            "gamma_vg_matched": gamma_vg,
            "beta": args.beta,
            "exact_bc_nll": exact["nll"],
            "exact_bc_activity1": exact["activity1"],
            "exact_bc_activity2": exact["activity2"],
            "bc_mf_value": bc_best["value"],
            "bc_gap": bc_best["value"] - exact["nll"],
            "bc_branch": bc_branch_label(bc_best["params"]),
            "bc_m1": m1,
            "bc_m2": m2,
            "bc_p1": p1,
            "bc_p2": p2,
            "bc_both_value": branch_value(bc_minima, "both"),
            "bc_feature1_value": branch_value(bc_minima, "feature1"),
            "bc_projected_grad_inf": bc_best["projected_grad_inf"],
            "vg_mf_aligned_value": vg_best["value"] + alignment,
            "vg_branch": vg_branch_label(vg_best["params"]),
            "vg_m1": vg_m1,
            "vg_m2": vg_m2,
            "vg_sign1": vg_best["sign1"],
            "vg_sign2": vg_best["sign2"],
            "vg_both_aligned_value": branch_value(vg_minima, "both") + alignment,
            "vg_feature1_aligned_value": branch_value(vg_minima, "feature1") + alignment,
            "bc_minus_aligned_vg": bc_best["value"] - (vg_best["value"] + alignment),
            "vg_projected_grad_inf": vg_best["projected_grad_inf"],
        })

    result_root = args.task_dir / "results"
    data_dir = result_root / "data"
    summary_dir = result_root / "summaries"
    data_dir.mkdir(parents=True, exist_ok=True)
    summary_dir.mkdir(parents=True, exist_ok=True)
    output = data_dir / f"{args.tag}.csv.gz"
    with gzip.open(output, "wt", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    elapsed = time.perf_counter() - started
    summary = {
        "status": "complete",
        "tag": args.tag,
        "mode": "fine_slice_chunk",
        "chunk_index": args.chunk_index,
        "n_chunks": args.n_chunks,
        "n_points_total": args.n_points,
        "n_points_chunk": len(rows),
        "w1_min": args.w1_min,
        "w1_max": args.w1_max,
        "w2": args.w2,
        "gamma_bc": args.gamma_bc,
        "gamma_vg_matched": gamma_vg,
        "beta": args.beta,
        "starts": args.starts,
        "maxiter": args.maxiter,
        "elapsed_seconds": elapsed,
        "bc_numerical_failure_count": bc_failures,
        "vg_numerical_failure_count": vg_failures,
        "bc_gap_violation_count_tol_1e_7": int(sum(row["bc_gap"] < -1e-7 for row in rows)),
        "bc_vg_branch_mismatch_count": int(sum(row["bc_branch"] != row["vg_branch"] for row in rows)),
        "core_sha256": CORE_SHA256,
        "python": sys.version,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "platform": platform.platform(),
        "hostname": platform.node(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
        "output_csv_gz": str(output),
    }
    with (summary_dir / f"{args.tag}.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps(summary, indent=2, sort_keys=True))
    if bc_failures or vg_failures or summary["bc_gap_violation_count_tol_1e_7"]:
        raise RuntimeError("fine-slice numerical audit failed")


if __name__ == "__main__":
    main()
