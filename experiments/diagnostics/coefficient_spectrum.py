#!/usr/bin/env python3
"""Aggregate gamma-wise coefficient-mass curves for matched BC/VG comparisons.

This reads the gamma-level table, reconstructs effective coefficients from the
saved path arrays, and writes only mean curves. It intentionally does not write
one row per path/rank, because that would be much larger than needed for the
diagnostic plot.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np


BC_METHODS = {"bc_full", "bc_no_sign_entropy", "bc_vg_variance"}


def to_float(x, default=float("nan")):
    try:
        if x is None or x == "":
            return default
        return float(x)
    except Exception:
        return default


def to_int(x, default=0):
    try:
        if x is None or x == "":
            return default
        return int(float(x))
    except Exception:
        return default


def gamma_label(x: str) -> str:
    v = to_float(x)
    if not math.isfinite(v):
        return str(x)
    return f"{v:g}"


def resolve_path(path_text: str) -> Path:
    """Handle /vf/users and /data path aliases on Biowulf."""
    p = Path(path_text)
    if p.is_file():
        return p

    user = os.environ.get("USER", "")
    s = str(p)
    candidates = []
    if user:
        candidates.append(s.replace(f"/vf/users/{user}/", f"/data/{user}/"))
        candidates.append(s.replace(f"/data/{user}/", f"/vf/users/{user}/"))
    candidates.append(s.replace("/vf/users/", "/data/"))
    candidates.append(s.replace("/data/", "/vf/users/"))

    for c in candidates:
        q = Path(c)
        if q.is_file():
            return q

    return p


def read_filtered_rows(path: Path, methods: set[str]) -> List[Dict[str, str]]:
    with path.open() as f:
        rows = [r for r in csv.DictReader(f) if r.get("method") in methods]
    rows.sort(key=lambda r: (r.get("output", ""), to_int(r.get("checkpoint_index"))))
    return rows


def latent_eff(npz, method: str, idx: int) -> np.ndarray:
    m = np.asarray(npz["m"][idx], dtype=np.float64)

    if method in BC_METHODS:
        p = np.asarray(npz["p"][idx], dtype=np.float64)
        w = np.asarray(npz["w"][idx], dtype=np.float64)
        return m * w * (2.0 * p - 1.0)

    v = np.asarray(npz["v"][idx], dtype=np.float64)
    return m * v


def update(acc, x: float):
    acc["n"] += 1
    acc["sum"] += x
    acc["sumsq"] += x * x


def mean_se(acc) -> Tuple[float, float]:
    n = acc["n"]
    if n == 0:
        return float("nan"), float("nan")
    mean = acc["sum"] / n
    if n <= 1:
        return mean, 0.0
    var = max(0.0, (acc["sumsq"] - n * mean * mean) / (n - 1))
    return mean, math.sqrt(var / n)


def writer(path: Path, fields: Iterable[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    f = path.open("w", newline="")
    w = csv.DictWriter(f, fieldnames=list(fields), extrasaction="ignore")
    w.writeheader()
    return f, w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-csv", required=True, type=Path)
    ap.add_argument("--output-dir", required=True, type=Path)
    ap.add_argument("--tag", default="gamma_matched")
    ap.add_argument("--methods", nargs="+", default=["bc_full", "vg"])
    ap.add_argument("--top-ranks", type=int, default=80)
    args = ap.parse_args()

    t0 = time.time()
    outdir = args.output_dir
    outdir.mkdir(parents=True, exist_ok=True)

    rows = read_filtered_rows(args.input_csv, set(args.methods))
    by_output: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for r in rows:
        by_output[r["output"]].append(r)

    curve_acc = defaultdict(lambda: {"n": 0, "sum": 0.0, "sumsq": 0.0})
    norm_acc = defaultdict(lambda: {"n": 0, "sum": 0.0, "sumsq": 0.0})
    l2_acc = defaultdict(lambda: {"n": 0, "sum": 0.0, "sumsq": 0.0})
    summary_acc = defaultdict(lambda: {"n": 0, "sum": 0.0, "sumsq": 0.0})
    curve_acc_by_dataset = defaultdict(lambda: {"n": 0, "sum": 0.0, "sumsq": 0.0})
    norm_acc_by_dataset = defaultdict(lambda: {"n": 0, "sum": 0.0, "sumsq": 0.0})
    l2_acc_by_dataset = defaultdict(lambda: {"n": 0, "sum": 0.0, "sumsq": 0.0})
    summary_acc_by_dataset = defaultdict(lambda: {"n": 0, "sum": 0.0, "sumsq": 0.0})
    curve_acc_by_dataset_M = defaultdict(lambda: {"n": 0, "sum": 0.0, "sumsq": 0.0})
    norm_acc_by_dataset_M = defaultdict(lambda: {"n": 0, "sum": 0.0, "sumsq": 0.0})
    l2_acc_by_dataset_M = defaultdict(lambda: {"n": 0, "sum": 0.0, "sumsq": 0.0})
    summary_acc_by_dataset_M = defaultdict(lambda: {"n": 0, "sum": 0.0, "sumsq": 0.0})
    failures = []

    for file_i, (output_text, group) in enumerate(by_output.items(), start=1):
        output = resolve_path(output_text)
        if not output.is_file():
            failures.append({"output": output_text, "error": "missing_output"})
            continue

        try:
            with np.load(output, allow_pickle=True) as npz:
                for r in group:
                    method = r["method"]
                    dataset = r.get("dataset", "")
                    mtr = r.get("M", "")
                    gamma = gamma_label(r.get("gamma_bc_old", ""))
                    idx = to_int(r.get("checkpoint_index"))
                    eff = latent_eff(npz, method, idx)

                    abs_eff = np.sort(np.abs(eff))[::-1]
                    if abs_eff.size == 0:
                        continue
                    top = min(args.top_ranks, abs_eff.size)
                    l1_total = float(np.sum(abs_eff))
                    l2_total = float(np.sum(abs_eff * abs_eff))
                    l1_cum = np.cumsum(abs_eff[:top])
                    l2_cum = np.cumsum(abs_eff[:top] * abs_eff[:top])
                    max_abs = max(float(abs_eff[0]), 1e-300)

                    for rank in range(1, top + 1):
                        key = (gamma, method, rank)
                        dataset_key = (dataset, gamma, method, rank)
                        dataset_M_key = (dataset, mtr, gamma, method, rank)
                        update(curve_acc[key], float(l1_cum[rank - 1] / max(l1_total, 1e-300)))
                        update(l2_acc[key], float(l2_cum[rank - 1] / max(l2_total, 1e-300)))
                        update(norm_acc[key], float(abs_eff[rank - 1] / max_abs))
                        update(curve_acc_by_dataset[dataset_key], float(l1_cum[rank - 1] / max(l1_total, 1e-300)))
                        update(l2_acc_by_dataset[dataset_key], float(l2_cum[rank - 1] / max(l2_total, 1e-300)))
                        update(norm_acc_by_dataset[dataset_key], float(abs_eff[rank - 1] / max_abs))
                        update(curve_acc_by_dataset_M[dataset_M_key], float(l1_cum[rank - 1] / max(l1_total, 1e-300)))
                        update(l2_acc_by_dataset_M[dataset_M_key], float(l2_cum[rank - 1] / max(l2_total, 1e-300)))
                        update(norm_acc_by_dataset_M[dataset_M_key], float(abs_eff[rank - 1] / max_abs))

                    for metric in [
                        "val_hard_err",
                        "test_hard_err",
                        "K",
                        "K_soft",
                        "sum_m",
                        "sum_abs_mq",
                        "eff_l1",
                        "eff_l2",
                        "eff_abs_max",
                    ]:
                        update(summary_acc[(gamma, method, metric)], to_float(r.get(metric)))
                        update(summary_acc_by_dataset[(dataset, gamma, method, metric)], to_float(r.get(metric)))
                        update(summary_acc_by_dataset_M[(dataset, mtr, gamma, method, metric)], to_float(r.get(metric)))
        except Exception as e:
            failures.append({"output": str(output), "error": repr(e)})

        if file_i % 100 == 0:
            print(f"processed files {file_i}/{len(by_output)}", flush=True)

    curve_fields = [
        "tag",
        "gamma_bc_old",
        "method",
        "rank",
        "n",
        "cum_l1_frac_mean",
        "cum_l1_frac_se",
        "cum_l2_frac_mean",
        "cum_l2_frac_se",
        "abs_eff_norm_mean",
        "abs_eff_norm_se",
    ]
    f, w = writer(outdir / f"{args.tag}_coeff_spectrum_top{args.top_ranks}_mean.csv", curve_fields)
    for gamma, method, rank in sorted(curve_acc.keys(), key=lambda k: (to_float(k[0]), k[1], k[2])):
        l1_mean, l1_se = mean_se(curve_acc[(gamma, method, rank)])
        l2_mean, l2_se = mean_se(l2_acc[(gamma, method, rank)])
        norm_mean, norm_se = mean_se(norm_acc[(gamma, method, rank)])
        w.writerow({
            "tag": args.tag,
            "gamma_bc_old": gamma,
            "method": method,
            "rank": rank,
            "n": curve_acc[(gamma, method, rank)]["n"],
            "cum_l1_frac_mean": l1_mean,
            "cum_l1_frac_se": l1_se,
            "cum_l2_frac_mean": l2_mean,
            "cum_l2_frac_se": l2_se,
            "abs_eff_norm_mean": norm_mean,
            "abs_eff_norm_se": norm_se,
        })
    f.close()

    curve_fields_by_dataset = [
        "tag",
        "dataset",
        "gamma_bc_old",
        "method",
        "rank",
        "n",
        "cum_l1_frac_mean",
        "cum_l1_frac_se",
        "cum_l2_frac_mean",
        "cum_l2_frac_se",
        "abs_eff_norm_mean",
        "abs_eff_norm_se",
    ]
    f, w = writer(outdir / f"{args.tag}_coeff_spectrum_top{args.top_ranks}_mean_by_dataset.csv", curve_fields_by_dataset)
    for dataset, gamma, method, rank in sorted(curve_acc_by_dataset.keys(), key=lambda k: (k[0], to_float(k[1]), k[2], k[3])):
        l1_mean, l1_se = mean_se(curve_acc_by_dataset[(dataset, gamma, method, rank)])
        l2_mean, l2_se = mean_se(l2_acc_by_dataset[(dataset, gamma, method, rank)])
        norm_mean, norm_se = mean_se(norm_acc_by_dataset[(dataset, gamma, method, rank)])
        w.writerow({
            "tag": args.tag,
            "dataset": dataset,
            "gamma_bc_old": gamma,
            "method": method,
            "rank": rank,
            "n": curve_acc_by_dataset[(dataset, gamma, method, rank)]["n"],
            "cum_l1_frac_mean": l1_mean,
            "cum_l1_frac_se": l1_se,
            "cum_l2_frac_mean": l2_mean,
            "cum_l2_frac_se": l2_se,
            "abs_eff_norm_mean": norm_mean,
            "abs_eff_norm_se": norm_se,
        })
    f.close()


    curve_fields_by_dataset_M = [
        "tag",
        "dataset",
        "M",
        "gamma_bc_old",
        "method",
        "rank",
        "n",
        "cum_l1_frac_mean",
        "cum_l1_frac_se",
        "cum_l2_frac_mean",
        "cum_l2_frac_se",
        "abs_eff_norm_mean",
        "abs_eff_norm_se",
    ]
    f, w = writer(outdir / f"{args.tag}_coeff_spectrum_top{args.top_ranks}_mean_by_dataset_M.csv", curve_fields_by_dataset_M)
    for dataset, mtr, gamma, method, rank in sorted(curve_acc_by_dataset_M.keys(), key=lambda k: (k[0], to_int(k[1]), to_float(k[2]), k[3], k[4])):
        l1_mean, l1_se = mean_se(curve_acc_by_dataset_M[(dataset, mtr, gamma, method, rank)])
        l2_mean, l2_se = mean_se(l2_acc_by_dataset_M[(dataset, mtr, gamma, method, rank)])
        norm_mean, norm_se = mean_se(norm_acc_by_dataset_M[(dataset, mtr, gamma, method, rank)])
        w.writerow({
            "tag": args.tag,
            "dataset": dataset,
            "M": mtr,
            "gamma_bc_old": gamma,
            "method": method,
            "rank": rank,
            "n": curve_acc_by_dataset_M[(dataset, mtr, gamma, method, rank)]["n"],
            "cum_l1_frac_mean": l1_mean,
            "cum_l1_frac_se": l1_se,
            "cum_l2_frac_mean": l2_mean,
            "cum_l2_frac_se": l2_se,
            "abs_eff_norm_mean": norm_mean,
            "abs_eff_norm_se": norm_se,
        })
    f.close()

    summary_metrics = [
        "val_hard_err",
        "test_hard_err",
        "K",
        "K_soft",
        "sum_m",
        "sum_abs_mq",
        "eff_l1",
        "eff_l2",
        "eff_abs_max",
    ]
    summary_fields = ["tag", "gamma_bc_old", "method", "n"]
    for metric in summary_metrics:
        summary_fields += [f"{metric}_mean", f"{metric}_se"]

    f, w = writer(outdir / f"{args.tag}_coeff_spectrum_summary_mean.csv", summary_fields)
    gamma_methods = sorted({(g, m) for g, m, _ in summary_acc.keys()}, key=lambda k: (to_float(k[0]), k[1]))
    for gamma, method in gamma_methods:
        out = {
            "tag": args.tag,
            "gamma_bc_old": gamma,
            "method": method,
            "n": summary_acc[(gamma, method, "test_hard_err")]["n"],
        }
        for metric in summary_metrics:
            m, se = mean_se(summary_acc[(gamma, method, metric)])
            out[f"{metric}_mean"] = m
            out[f"{metric}_se"] = se
        w.writerow(out)
    f.close()

    summary_fields_by_dataset = ["tag", "dataset", "gamma_bc_old", "method", "n"]
    for metric in summary_metrics:
        summary_fields_by_dataset += [f"{metric}_mean", f"{metric}_se"]

    f, w = writer(outdir / f"{args.tag}_coeff_spectrum_summary_mean_by_dataset.csv", summary_fields_by_dataset)
    dataset_gamma_methods = sorted(
        {(d, g, m) for d, g, m, _ in summary_acc_by_dataset.keys()},
        key=lambda k: (k[0], to_float(k[1]), k[2]),
    )
    for dataset, gamma, method in dataset_gamma_methods:
        out = {
            "tag": args.tag,
            "dataset": dataset,
            "gamma_bc_old": gamma,
            "method": method,
            "n": summary_acc_by_dataset[(dataset, gamma, method, "test_hard_err")]["n"],
        }
        for metric in summary_metrics:
            m, se = mean_se(summary_acc_by_dataset[(dataset, gamma, method, metric)])
            out[f"{metric}_mean"] = m
            out[f"{metric}_se"] = se
        w.writerow(out)
    f.close()


    summary_fields_by_dataset_M = ["tag", "dataset", "M", "gamma_bc_old", "method", "n"]
    for metric in summary_metrics:
        summary_fields_by_dataset_M += [f"{metric}_mean", f"{metric}_se"]

    f, w = writer(outdir / f"{args.tag}_coeff_spectrum_summary_mean_by_dataset_M.csv", summary_fields_by_dataset_M)
    dataset_M_gamma_methods = sorted(
        {(d, mt, g, m) for d, mt, g, m, _ in summary_acc_by_dataset_M.keys()},
        key=lambda k: (k[0], to_int(k[1]), to_float(k[2]), k[3]),
    )
    for dataset, mtr, gamma, method in dataset_M_gamma_methods:
        out = {
            "tag": args.tag,
            "dataset": dataset,
            "M": mtr,
            "gamma_bc_old": gamma,
            "method": method,
            "n": summary_acc_by_dataset_M[(dataset, mtr, gamma, method, "test_hard_err")]["n"],
        }
        for metric in summary_metrics:
            m, se = mean_se(summary_acc_by_dataset_M[(dataset, mtr, gamma, method, metric)])
            out[f"{metric}_mean"] = m
            out[f"{metric}_se"] = se
        w.writerow(out)
    f.close()

    if failures:
        f, w = writer(outdir / f"{args.tag}_coeff_spectrum_failures.csv", ["output", "error"])
        for failure in failures:
            w.writerow(failure)
        f.close()

    with (outdir / f"{args.tag}_coeff_spectrum_summary.json").open("w") as f:
        json.dump({
            "tag": args.tag,
            "input_csv": str(args.input_csv),
            "input_rows_after_filtering": len(rows),
            "output_files": len(by_output),
            "failure_count": len(failures),
            "top_ranks": args.top_ranks,
            "elapsed_sec": time.time() - t0,
        }, f, indent=2, sort_keys=True)

    print(f"done rows={len(rows)} files={len(by_output)} failures={len(failures)} elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
