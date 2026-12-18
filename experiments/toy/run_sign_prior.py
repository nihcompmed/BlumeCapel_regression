#!/usr/bin/env python3
"""Run one delta-aware fixed-beta landscape on the manuscript toy dataset."""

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

from blumecapel.toy_sign_prior import (
    BRANCHES,
    bc_branch_label,
    branch_minima,
    exact_bc_stats,
    legacy_vg_gamma,
    make_toy_data,
    negative_sector_vg_gamma,
    positive_probability,
    positive_sector_vg_gamma,
    profile_vg,
    solve_bc,
    vg_alignment_constant,
    vg_branch_label,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--gamma-bc", type=float, required=True)
    parser.add_argument("--delta", type=float, required=True)
    parser.add_argument("--beta", type=float, default=4.0)
    parser.add_argument("--starts", type=int, default=12)
    parser.add_argument("--maxiter", type=int, default=750)
    parser.add_argument("--seed", type=int, default=260921005)
    parser.add_argument("--grid-size", type=int, default=51)
    parser.add_argument("--w-min", type=float, default=0.5)
    parser.add_argument("--w-max", type=float, default=4.5)
    parser.add_argument("--task-dir", type=Path, required=True)
    return parser.parse_args()


def put_branch_values(row, prefix, minima, offset=0.0):
    for branch in BRANCHES:
        candidate = minima.get(branch)
        row[f"{prefix}_{branch}_value"] = (
            float(candidate["value"]) + float(offset)
            if candidate is not None else float("nan")
        )


def vg_fields(gamma_bc, delta):
    return {
        "activity": float(gamma_bc),
        "legacy": legacy_vg_gamma(gamma_bc),
        "positive_sector": positive_sector_vg_gamma(gamma_bc, delta),
        "negative_sector": negative_sector_vg_gamma(gamma_bc, delta),
    }


def main():
    args = parse_args()
    started = time.perf_counter()
    data = make_toy_data(seed=42, M=30)
    values = np.linspace(args.w_min, args.w_max, args.grid_size)
    points = [(float(w1), float(w2)) for w2 in values for w1 in values]
    fields = vg_fields(args.gamma_bc, args.delta)
    legacy_alignment = vg_alignment_constant(
        args.gamma_bc, fields["legacy"]
    )

    rows = []
    failure_counts = {"bc": 0, "vg_activity": 0, "vg_legacy": 0}
    for point_index, (w1, w2) in enumerate(points):
        point_seed = int(args.seed) + 100003 * point_index
        exact_bc = exact_bc_stats(
            data, w1, w2, args.gamma_bc, args.delta, args.beta
        )
        bc_solutions = solve_bc(
            data, w1, w2, args.gamma_bc, args.delta, args.beta,
            args.starts, seed=point_seed, maxiter=args.maxiter,
        )
        bc_best = bc_solutions[0]
        bc_minima = branch_minima(bc_solutions, bc_branch_label)
        failure_counts["bc"] += int(
            not bc_best["success"] and bc_best["projected_grad_inf"] > 1e-5
        )

        vg_activity = profile_vg(
            data, w1, w2, fields["activity"], args.beta, args.starts,
            seed=point_seed + 700001, maxiter=args.maxiter,
        )
        vg_legacy = profile_vg(
            data, w1, w2, fields["legacy"], args.beta, args.starts,
            seed=point_seed + 1700009, maxiter=args.maxiter,
        )

        for name, result in (("vg_activity", vg_activity),
                             ("vg_legacy", vg_legacy)):
            best = result["mf_best"]
            failure_counts[name] += int(
                not best["success"] and best["projected_grad_inf"] > 1e-5
            )

        bc_m1, bc_m2, bc_p1, bc_p2 = bc_best["params"]
        activity_best = vg_activity["mf_best"]
        activity_exact = vg_activity["exact_best"]
        activity_m1, activity_m2 = activity_best["params"]
        legacy_best = vg_legacy["mf_best"]
        legacy_exact = vg_legacy["exact_best"]
        legacy_m1, legacy_m2 = legacy_best["params"]

        row = {
            "tag": args.tag,
            "point_index": point_index,
            "gamma_bc": args.gamma_bc,
            "delta": args.delta,
            "prior_positive_given_active": positive_probability(args.delta),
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
            "bc_m1": bc_m1,
            "bc_m2": bc_m2,
            "bc_p1": bc_p1,
            "bc_p2": bc_p2,
            "bc_effective1": w1 * bc_m1 * (2.0 * bc_p1 - 1.0),
            "bc_effective2": w2 * bc_m2 * (2.0 * bc_p2 - 1.0),
            "bc_branch": bc_branch_label(bc_best["params"]),
            "gamma_vg_activity": fields["activity"],
            "vg_activity_exact_nll": activity_exact["nll"],
            "vg_activity_exact_sign1": activity_exact["sign1"],
            "vg_activity_exact_sign2": activity_exact["sign2"],
            "vg_activity_mf_value": activity_best["value"],
            "vg_activity_gap": activity_best["value"] - activity_exact["nll"],
            "vg_activity_success": int(activity_best["success"]),
            "vg_activity_projected_grad_inf": activity_best["projected_grad_inf"],
            "vg_activity_m1": activity_m1,
            "vg_activity_m2": activity_m2,
            "vg_activity_sign1": activity_best["sign1"],
            "vg_activity_sign2": activity_best["sign2"],
            "vg_activity_effective1": w1 * activity_m1 * activity_best["sign1"],
            "vg_activity_effective2": w2 * activity_m2 * activity_best["sign2"],
            "vg_activity_branch": vg_branch_label(activity_best["params"]),
            "bc_minus_vg_activity_mf": bc_best["value"] - activity_best["value"],
            "gamma_vg_legacy": fields["legacy"],
            "vg_legacy_alignment_constant": legacy_alignment,
            "vg_legacy_exact_raw_nll": legacy_exact["nll"],
            "vg_legacy_exact_aligned_nll": legacy_exact["nll"] + legacy_alignment,
            "vg_legacy_exact_sign1": legacy_exact["sign1"],
            "vg_legacy_exact_sign2": legacy_exact["sign2"],
            "vg_legacy_mf_raw_value": legacy_best["value"],
            "vg_legacy_mf_aligned_value": legacy_best["value"] + legacy_alignment,
            "vg_legacy_gap": legacy_best["value"] - legacy_exact["nll"],
            "vg_legacy_success": int(legacy_best["success"]),
            "vg_legacy_projected_grad_inf": legacy_best["projected_grad_inf"],
            "vg_legacy_m1": legacy_m1,
            "vg_legacy_m2": legacy_m2,
            "vg_legacy_sign1": legacy_best["sign1"],
            "vg_legacy_sign2": legacy_best["sign2"],
            "vg_legacy_effective1": w1 * legacy_m1 * legacy_best["sign1"],
            "vg_legacy_effective2": w2 * legacy_m2 * legacy_best["sign2"],
            "vg_legacy_branch": vg_branch_label(legacy_best["params"]),
            "bc_minus_aligned_vg_legacy_mf": (
                bc_best["value"] - legacy_best["value"] - legacy_alignment
            ),
            "gamma_vg_positive_sector": fields["positive_sector"],
            "gamma_vg_negative_sector": fields["negative_sector"],
        }
        put_branch_values(row, "bc_branch", bc_minima)
        put_branch_values(
            row, "vg_activity_branch",
            branch_minima(vg_activity["mf_candidates"], vg_branch_label),
        )
        put_branch_values(
            row, "vg_legacy_aligned_branch",
            branch_minima(vg_legacy["mf_candidates"], vg_branch_label),
            legacy_alignment,
        )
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
    activity_gaps = np.asarray([row["vg_activity_gap"] for row in rows])
    legacy_gaps = np.asarray([row["vg_legacy_gap"] for row in rows])
    summary = {
        "status": "complete",
        "tag": args.tag,
        "gamma_bc": args.gamma_bc,
        "delta": args.delta,
        "prior_positive_given_active": positive_probability(args.delta),
        "gamma_vg_activity": fields["activity"],
        "gamma_vg_legacy": fields["legacy"],
        "gamma_vg_positive_sector": fields["positive_sector"],
        "gamma_vg_negative_sector": fields["negative_sector"],
        "vg_legacy_alignment_constant": legacy_alignment,
        "beta": args.beta,
        "starts": args.starts,
        "maxiter": args.maxiter,
        "n_points": len(rows),
        "elapsed_seconds": elapsed,
        "seconds_per_point": elapsed / len(rows),
        "bc_numerical_failure_count": failure_counts["bc"],
        "vg_activity_numerical_failure_count": failure_counts["vg_activity"],
        "vg_legacy_numerical_failure_count": failure_counts["vg_legacy"],
        "bc_gap_violation_count_tol_1e_7": int(np.sum(bc_gaps < -1e-7)),
        "vg_activity_gap_violation_count_tol_1e_7": int(
            np.sum(activity_gaps < -1e-7)
        ),
        "vg_legacy_gap_violation_count_tol_1e_7": int(
            np.sum(legacy_gaps < -1e-7)
        ),
        "bc_min_gap": float(np.min(bc_gaps)),
        "vg_activity_min_gap": float(np.min(activity_gaps)),
        "vg_legacy_min_gap": float(np.min(legacy_gaps)),
        "bc_vg_activity_branch_mismatch_count": int(sum(
            row["bc_branch"] != row["vg_activity_branch"] for row in rows
        )),
        "bc_vg_legacy_branch_mismatch_count": int(sum(
            row["bc_branch"] != row["vg_legacy_branch"] for row in rows
        )),
        "toy_seed": data.seed,
        "M": data.M,
        "predictor_noise_sd": 0.1,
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
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
        handle.write("\n")

    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    audit_keys = [key for key in summary if key.endswith("violation_count_tol_1e_7")]
    if any(summary[key] for key in audit_keys):
        raise RuntimeError("variational-bound audit failed")
    if any(failure_counts.values()):
        raise RuntimeError("numerical KKT audit failed")


if __name__ == "__main__":
    main()
