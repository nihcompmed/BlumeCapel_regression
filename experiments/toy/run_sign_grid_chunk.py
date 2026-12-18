#!/usr/bin/env python3
"""Compare BC, full signed VG, and positive-quadrant VG on one grid chunk."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import platform
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import scipy

from _slice_core import (
    CORE_SHA256,
    bc_branch_label,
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
    parser.add_argument("--grid-size", type=int, default=100)
    parser.add_argument("--w-min", type=float, default=0.5)
    parser.add_argument("--w-max", type=float, default=4.5)
    parser.add_argument("--gamma-bc", type=float, default=10.0)
    parser.add_argument("--beta", type=float, default=4.0)
    parser.add_argument("--starts", type=int, default=12)
    parser.add_argument("--maxiter", type=int, default=750)
    parser.add_argument("--seed", type=int, default=260722103)
    return parser.parse_args()


def best_positive_candidate(candidates):
    eligible = [
        candidate for candidate in candidates
        if candidate["sign1"] == 1 and candidate["sign2"] == 1
    ]
    if not eligible:
        raise RuntimeError("positive-sign VG candidate was not found")
    return min(eligible, key=lambda item: item["value"])


def main():
    args = parse_args()
    if not 0 <= args.chunk_index < args.n_chunks:
        raise ValueError("chunk-index must satisfy 0 <= index < n-chunks")
    started = time.perf_counter()
    data = make_toy_data(seed=42, M=30)
    gamma_vg = matched_vg_gamma(args.gamma_bc)
    alignment = vg_alignment_constant(args.gamma_bc)
    values = np.linspace(args.w_min, args.w_max, args.grid_size)
    w2_indices = list(range(args.chunk_index, args.grid_size, args.n_chunks))

    rows = []
    bc_failures = 0
    signed_failures = 0
    positive_failures = 0
    for w2_index in w2_indices:
        w2 = float(values[w2_index])
        for w1_index, w1_value in enumerate(values):
            w1 = float(w1_value)
            global_index = w2_index * args.grid_size + w1_index
            point_seed = int(args.seed) + 100003 * global_index
            exact = exact_bc_stats(data, w1, w2, args.gamma_bc, args.beta)
            bc_best = solve_bc(
                data, w1, w2, args.gamma_bc, args.beta, args.starts,
                seed=point_seed, maxiter=args.maxiter,
            )[0]
            bc_failures += int(
                not bc_best["success"] and bc_best["projected_grad_inf"] > 1e-5
            )

            vg = profile_vg(
                data, w1, w2, gamma_vg, args.beta, args.starts,
                seed=point_seed + 700001, maxiter=args.maxiter,
            )
            signed_best = vg["mf_best"]
            positive_best = best_positive_candidate(vg["mf_candidates"])
            signed_failures += int(
                not signed_best["success"] and signed_best["projected_grad_inf"] > 1e-5
            )
            positive_failures += int(
                not positive_best["success"] and positive_best["projected_grad_inf"] > 1e-5
            )
            bc_label = bc_branch_label(bc_best["params"])
            signed_label = vg_branch_label(signed_best["params"])
            positive_label = vg_branch_label(positive_best["params"])
            m1, m2, p1, p2 = bc_best["params"]
            rows.append({
                "global_index": global_index,
                "w1_index": w1_index,
                "w2_index": w2_index,
                "w1": w1,
                "w2": w2,
                "gamma_bc": args.gamma_bc,
                "gamma_vg_matched": gamma_vg,
                "beta": args.beta,
                "exact_bc_nll": exact["nll"],
                "bc_value": bc_best["value"],
                "bc_branch": bc_label,
                "bc_m1": m1,
                "bc_m2": m2,
                "bc_p1": p1,
                "bc_p2": p2,
                "signed_vg_aligned_value": signed_best["value"] + alignment,
                "signed_vg_branch": signed_label,
                "signed_vg_m1": signed_best["params"][0],
                "signed_vg_m2": signed_best["params"][1],
                "signed_vg_sign1": signed_best["sign1"],
                "signed_vg_sign2": signed_best["sign2"],
                "positive_vg_aligned_value": positive_best["value"] + alignment,
                "positive_vg_branch": positive_label,
                "positive_vg_m1": positive_best["params"][0],
                "positive_vg_m2": positive_best["params"][1],
                "bc_signed_branch_match": int(bc_label == signed_label),
                "bc_positive_branch_match": int(bc_label == positive_label),
                "bc_minus_signed_value": bc_best["value"] - (signed_best["value"] + alignment),
                "positive_minus_signed_value": positive_best["value"] - signed_best["value"],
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

    signed_mismatches = [row for row in rows if not row["bc_signed_branch_match"]]
    positive_mismatches = [row for row in rows if not row["bc_positive_branch_match"]]
    positive_breakdown = Counter(
        (row["bc_branch"], row["positive_vg_branch"])
        for row in positive_mismatches
    )
    elapsed = time.perf_counter() - started
    summary = {
        "status": "complete",
        "tag": args.tag,
        "mode": "sign_grid_chunk",
        "chunk_index": args.chunk_index,
        "n_chunks": args.n_chunks,
        "grid_size": args.grid_size,
        "n_points_chunk": len(rows),
        "gamma_bc": args.gamma_bc,
        "gamma_vg_matched": gamma_vg,
        "beta": args.beta,
        "starts": args.starts,
        "maxiter": args.maxiter,
        "elapsed_seconds": elapsed,
        "bc_numerical_failure_count": bc_failures,
        "signed_vg_numerical_failure_count": signed_failures,
        "positive_vg_numerical_failure_count": positive_failures,
        "bc_signed_branch_mismatch_count": len(signed_mismatches),
        "bc_positive_branch_mismatch_count": len(positive_mismatches),
        "bc_positive_mismatch_breakdown": {
            f"{key[0]}__{key[1]}": value
            for key, value in sorted(positive_breakdown.items())
        },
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
    if bc_failures or signed_failures or positive_failures:
        raise RuntimeError("sign-grid numerical audit failed")


if __name__ == "__main__":
    main()
