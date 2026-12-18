#!/usr/bin/env python3
"""Merge Task-003 chunks and produce final audit tables."""

from __future__ import annotations

import csv
import gzip
import json
import math
import sys
from collections import Counter
from pathlib import Path


def read_rows(paths):
    rows = []
    for path in paths:
        with gzip.open(path, "rt", newline="") as handle:
            rows.extend(dict(row) for row in csv.DictReader(handle))
    return rows


def write_rows(path, rows):
    with gzip.open(path, "wt", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def as_float(row, key):
    return float(row[key])


def first_transition(rows, key):
    for index in range(1, len(rows)):
        if rows[index][key] != rows[index - 1][key]:
            return index
    raise RuntimeError(f"No transition found for {key}")


def quadratic_vertex(x1, y1, x2, y2, x3, y3):
    denominator = (x1 - x2) * (x1 - x3) * (x2 - x3)
    a = (x3 * (y2 - y1) + x2 * (y1 - y3) + x1 * (y3 - y2)) / denominator
    b = (x3 * x3 * (y1 - y2) + x2 * x2 * (y3 - y1) + x1 * x1 * (y2 - y3)) / denominator
    return -b / (2.0 * a), 2.0 * a


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task-dir', type=Path, required=True, help='Output root used by the four slice and four grid chunks')
    args = parser.parse_args()
    task_dir = args.task_dir.resolve()
    data_dir = task_dir / "results" / "data"
    table_dir = task_dir / "results" / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)

    fine_paths = sorted(data_dir.glob("fine_slice_chunk*.csv.gz"))
    grid_paths = sorted(data_dir.glob("sign_grid_chunk*.csv.gz"))
    if len(fine_paths) != 4 or len(grid_paths) != 4:
        raise RuntimeError(
            f"Expected four fine and four grid chunks; found {len(fine_paths)} and {len(grid_paths)}"
        )

    fine = read_rows(fine_paths)
    fine.sort(key=lambda row: int(row["global_index"]))
    grid = read_rows(grid_paths)
    grid.sort(key=lambda row: int(row["global_index"]))
    if len(fine) != 1201:
        raise RuntimeError(f"Expected 1201 fine points, found {len(fine)}")
    if len(grid) != 10000:
        raise RuntimeError(f"Expected 10000 grid points, found {len(grid)}")

    write_rows(data_dir / "fine_slice_merged.csv.gz", fine)
    write_rows(data_dir / "sign_grid_merged.csv.gz", grid)

    peak_index = max(range(len(fine)), key=lambda i: as_float(fine[i], "exact_bc_nll"))
    if peak_index in (0, len(fine) - 1):
        raise RuntimeError("Exact peak lies on the fine-slice boundary")
    x1, x2, x3 = [as_float(fine[i], "w1") for i in (peak_index - 1, peak_index, peak_index + 1)]
    y1, y2, y3 = [as_float(fine[i], "exact_bc_nll") for i in (peak_index - 1, peak_index, peak_index + 1)]
    exact_peak, exact_curvature = quadratic_vertex(x1, y1, x2, y2, x3, y3)

    bc_index = first_transition(fine, "bc_branch")
    vg_index = first_transition(fine, "vg_branch")
    bc_lo, bc_hi = fine[bc_index - 1], fine[bc_index]
    vg_lo, vg_hi = fine[vg_index - 1], fine[vg_index]
    bc_midpoint = 0.5 * (as_float(bc_lo, "w1") + as_float(bc_hi, "w1"))
    vg_midpoint = 0.5 * (as_float(vg_lo, "w1") + as_float(vg_hi, "w1"))

    signed_mismatch = [row for row in grid if row["bc_signed_branch_match"] == "0"]
    positive_mismatch = [row for row in grid if row["bc_positive_branch_match"] == "0"]
    breakdown = Counter(
        (row["bc_branch"], row["positive_vg_branch"])
        for row in positive_mismatch
    )
    signed_deltas = [abs(as_float(row, "bc_minus_signed_value")) for row in grid]
    positive_penalties = [as_float(row, "positive_minus_signed_value") for row in grid]

    report = {
        "status": "analysis_complete",
        "fine_slice": {
            "n_points": len(fine),
            "grid_step": as_float(fine[1], "w1") - as_float(fine[0], "w1"),
            "exact_negative_log_marginal_peak_w1_quadratic": exact_peak,
            "exact_second_derivative_at_peak": exact_curvature,
            "bc_switch_interval": [as_float(bc_lo, "w1"), as_float(bc_hi, "w1")],
            "bc_switch_midpoint": bc_midpoint,
            "vg_switch_interval": [as_float(vg_lo, "w1"), as_float(vg_hi, "w1")],
            "vg_switch_midpoint": vg_midpoint,
            "bc_left": {key: bc_lo[key] for key in ("bc_branch", "bc_m1", "bc_m2", "bc_p1", "bc_p2")},
            "bc_right": {key: bc_hi[key] for key in ("bc_branch", "bc_m1", "bc_m2", "bc_p1", "bc_p2")},
            "vg_left": {key: vg_lo[key] for key in ("vg_branch", "vg_m1", "vg_m2", "vg_sign1", "vg_sign2")},
            "vg_right": {key: vg_hi[key] for key in ("vg_branch", "vg_m1", "vg_m2", "vg_sign1", "vg_sign2")},
        },
        "sign_grid": {
            "n_points": len(grid),
            "bc_vs_full_signed_vg_mismatch_count": len(signed_mismatch),
            "bc_vs_full_signed_vg_mismatch_fraction": len(signed_mismatch) / len(grid),
            "bc_vs_positive_vg_mismatch_count": len(positive_mismatch),
            "bc_vs_positive_vg_mismatch_fraction": len(positive_mismatch) / len(grid),
            "positive_vg_mismatch_breakdown": {
                f"{key[0]}__{key[1]}": value for key, value in sorted(breakdown.items())
            },
            "max_abs_bc_minus_full_signed_vg_value": max(signed_deltas),
            "max_positive_quadrant_objective_penalty": max(positive_penalties),
        },
    }
    (table_dir / "task003_final_metrics.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    markdown = [
        "# Task003 final metrics",
        "",
        "| Quantity | Value |",
        "|---|---:|",
        f"| Exact negative-log-marginal peak, w1 | {exact_peak:.8f} |",
        f"| Exact second derivative | {exact_curvature:.6f} |",
        f"| BC switch midpoint | {bc_midpoint:.8f} |",
        f"| Signed-VG switch midpoint | {vg_midpoint:.8f} |",
        f"| BC/full-signed-VG mismatches | {len(signed_mismatch)} / {len(grid)} |",
        f"| BC/positive-VG mismatches | {len(positive_mismatch)} / {len(grid)} |",
        "",
        "## Positive-VG mismatch breakdown",
        "",
    ]
    for key, value in sorted(breakdown.items()):
        markdown.append(f"- BC `{key[0]}` versus positive VG `{key[1]}`: {value}")
    (table_dir / "task003_final_metrics.md").write_text(
        "\n".join(markdown) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
