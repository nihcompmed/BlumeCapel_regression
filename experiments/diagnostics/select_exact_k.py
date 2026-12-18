#!/usr/bin/env python3
"""Aggregate strict exact-K checkpoints from task021 path NPZ files.

This script is intentionally stricter than a nearest-K diagnostic.  A checkpoint
is eligible only if its hard-pruned integer support size K equals --target-k.
If a path has no such checkpoint, it is reported as missing rather than being
replaced by a nearby K.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np


BASE_KEYS = ["tag", "dataset", "M", "method", "repeat", "path_seed", "direction", "stem"]
SCALAR_KEYS = [
    "gamma_bc_old", "gamma_reported", "gamma_objective", "gamma_order_index",
    "gamma_idx", "local_step", "global_step", "loss", "rss", "varcorr",
    "neg_entropy_m", "neg_entropy_p", "prior", "K_soft", "K",
    "train_soft_err", "val_soft_err", "test_soft_err", "train_hard_err",
    "val_hard_err", "test_hard_err", "sum_m", "sum_abs_mq", "mean_abs_q",
    "U_sign", "Uw_sign", "exact_tp", "exact_fp", "exact_fn",
    "exact_precision", "exact_recall", "exact_f1", "block_tp", "block_fp",
    "block_fn", "block_precision", "block_recall", "block_f1",
]
EXTRA_KEYS = [
    "checkpoint_index", "selection_scope", "target_k", "n_exact_k_checkpoints",
    "n_eval", "weighted_sign_uncertainty", "data_npz", "output",
]
SUMMARY_KEYS = BASE_KEYS + SCALAR_KEYS + EXTRA_KEYS
MISSING_KEYS = BASE_KEYS + [
    "target_k", "nearest_K", "nearest_K_dist", "nearest_val_hard_err",
    "nearest_gamma_reported", "n_eval", "data_npz", "output",
]
METHOD_ORDER = ["bc_full", "bc_no_sign_entropy", "bc_vg_variance", "vg"]
PAIR_METRICS = [
    "test_hard_err", "val_hard_err", "train_hard_err", "exact_precision",
    "exact_recall", "exact_f1", "block_precision", "block_recall", "block_f1",
    "K", "K_soft", "gamma_reported", "sum_m", "sum_abs_mq",
    "weighted_sign_uncertainty",
]


def csv_value(value):
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return ""
    return value


def open_writer(path: Path, fieldnames: List[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("w", newline="")
    writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    return handle, writer


def read_manifest(path: Path) -> List[Dict[str, str]]:
    with path.open() as handle:
        return list(csv.DictReader(handle))


def materialize_npz(npz) -> Dict[str, np.ndarray]:
    return {key: np.asarray(npz[key]) for key in npz.files if key != "meta_json"}


def scalar_at(arrays: Dict[str, np.ndarray], key: str, idx: int):
    if key not in arrays:
        return np.nan
    return np.asarray(arrays[key])[idx].item()


def weighted_sign_uncertainty(arrays: Dict[str, np.ndarray], method: str, idx: int) -> float:
    if method == "vg":
        return 0.0
    if not {"m", "p"}.issubset(arrays):
        return np.nan
    m = np.asarray(arrays["m"][idx], dtype=np.float64)
    p = np.asarray(arrays["p"][idx], dtype=np.float64)
    denom = max(float(np.sum(m)), 1e-12)
    return float(np.sum(m * 4.0 * p * (1.0 - p)) / denom)


def selected_row(row: Dict[str, str], arrays: Dict[str, np.ndarray], idx: int, target_k: int, scope: str) -> Dict[str, object]:
    out = {key: row.get(key, "") for key in BASE_KEYS}
    for key in SCALAR_KEYS:
        out[key] = scalar_at(arrays, key, idx)
    out["weighted_sign_uncertainty"] = weighted_sign_uncertainty(arrays, row["method"], idx)
    out["checkpoint_index"] = int(idx)
    out["selection_scope"] = scope
    out["target_k"] = int(target_k)
    out["n_exact_k_checkpoints"] = int(np.sum(np.asarray(arrays["K"], dtype=np.int64) == int(target_k)))
    out["n_eval"] = int(len(arrays["K"]))
    out["data_npz"] = row.get("data_npz", "")
    out["output"] = row.get("output", "")
    return {key: csv_value(out.get(key, "")) for key in SUMMARY_KEYS}


def missing_row(row: Dict[str, str], arrays: Dict[str, np.ndarray], target_k: int) -> Dict[str, object]:
    K = np.asarray(arrays["K"], dtype=np.int64)
    val = np.asarray(arrays["val_hard_err"], dtype=np.float64)
    dist = np.abs(K - int(target_k))
    idx = int(np.lexsort((val, dist))[0])
    out = {key: row.get(key, "") for key in BASE_KEYS}
    out.update({
        "target_k": int(target_k),
        "nearest_K": int(K[idx]),
        "nearest_K_dist": int(dist[idx]),
        "nearest_val_hard_err": float(val[idx]),
        "nearest_gamma_reported": scalar_at(arrays, "gamma_reported", idx),
        "n_eval": int(len(K)),
        "data_npz": row.get("data_npz", ""),
        "output": row.get("output", ""),
    })
    return {key: csv_value(out.get(key, "")) for key in MISSING_KEYS}


def choose_path_exact_k(row: Dict[str, str], arrays: Dict[str, np.ndarray], target_k: int):
    K = np.asarray(arrays["K"], dtype=np.int64)
    where = np.flatnonzero(K == int(target_k))
    if len(where) == 0:
        return None
    val = np.asarray(arrays["val_hard_err"], dtype=np.float64)
    test = np.asarray(arrays["test_hard_err"], dtype=np.float64)
    gamma = np.asarray(arrays["gamma_reported"], dtype=np.float64)
    order = np.lexsort((gamma[where], test[where], val[where]))
    return int(where[int(order[0])])


def write_rows(path: Path, fieldnames: List[str], rows: List[Dict[str, object]]) -> None:
    handle, writer = open_writer(path, fieldnames)
    try:
        for row in rows:
            writer.writerow({key: csv_value(row.get(key, "")) for key in fieldnames})
    finally:
        handle.close()


def pair_repeat_rows(repeat_rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    groups: Dict[tuple, Dict[str, Dict[str, object]]] = {}
    for row in repeat_rows:
        key = (row["tag"], row["dataset"], row["M"], row["repeat"])
        groups.setdefault(key, {})[str(row["method"])] = row
    out_rows = []
    for key, by_method in sorted(groups.items()):
        out = {
            "tag": key[0],
            "dataset": key[1],
            "M": key[2],
            "repeat": key[3],
            "method_count": len(by_method),
        }
        for method in METHOD_ORDER:
            method_row = by_method.get(method)
            for metric in PAIR_METRICS:
                out[f"{method}__{metric}"] = method_row.get(metric, "") if method_row else ""
        out_rows.append(out)
    return out_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--target-k", type=int, default=4)
    parser.add_argument("--max-paths", type=int, default=0)
    parser.add_argument("--progress-every", type=int, default=100)
    args = parser.parse_args()

    t0 = time.perf_counter()
    manifest = Path(args.manifest)
    outdir = Path(args.output_dir)
    rows = read_manifest(manifest)
    if args.max_paths:
        rows = rows[: int(args.max_paths)]

    path_exact = []
    path_missing = []
    failures = []
    for i, row in enumerate(rows, start=1):
        output = Path(row["output"])
        if not output.is_file():
            failures.append({"row": i, "output": str(output), "error": "missing_output"})
            continue
        try:
            with np.load(output, allow_pickle=True) as npz:
                arrays = materialize_npz(npz)
            idx = choose_path_exact_k(row, arrays, int(args.target_k))
            if idx is None:
                path_missing.append(missing_row(row, arrays, int(args.target_k)))
            else:
                path_exact.append(selected_row(row, arrays, idx, int(args.target_k), "path_exact_k_best_val"))
        except Exception as exc:
            failures.append({"row": i, "output": str(output), "error": repr(exc)})
        if args.progress_every and (i % int(args.progress_every) == 0 or i == len(rows)):
            print(f"processed {i}/{len(rows)} paths elapsed_sec={time.perf_counter() - t0:.1f}", flush=True)

    path_exact_df = path_exact
    write_rows(outdir / f"exactK{args.target_k}_path_best.csv", SUMMARY_KEYS, path_exact_df)
    write_rows(outdir / f"exactK{args.target_k}_path_missing.csv", MISSING_KEYS, path_missing)

    # Select one exact-K path per dataset/M/method/repeat by validation error.
    grouped: Dict[tuple, List[Dict[str, object]]] = {}
    for row in path_exact:
        key = (row["dataset"], row["M"], row["method"], row["repeat"])
        grouped.setdefault(key, []).append(row)
    repeat_rows = []
    for key, candidates in grouped.items():
        candidates = sorted(
            candidates,
            key=lambda r: (float(r["val_hard_err"]), float(r["test_hard_err"]), int(r["path_seed"]), str(r["direction"])),
        )
        chosen = dict(candidates[0])
        chosen["selection_scope"] = "repeat_exact_k_best_val"
        repeat_rows.append(chosen)
    write_rows(outdir / f"exactK{args.target_k}_repeat_selected.csv", SUMMARY_KEYS, repeat_rows)

    pair_rows = pair_repeat_rows(repeat_rows)
    pair_keys = ["tag", "dataset", "M", "repeat", "method_count"]
    for method in METHOD_ORDER:
        pair_keys.extend([f"{method}__{metric}" for metric in PAIR_METRICS])
    write_rows(outdir / f"exactK{args.target_k}_paired_repeat_selected.csv", pair_keys, pair_rows)

    if failures:
        write_rows(outdir / f"exactK{args.target_k}_failures.csv", ["row", "output", "error"], failures)

    summary = {
        "manifest": str(manifest),
        "output_dir": str(outdir),
        "target_k": int(args.target_k),
        "input_paths": len(rows),
        "path_exact_rows": len(path_exact),
        "path_missing_rows": len(path_missing),
        "repeat_selected_rows": len(repeat_rows),
        "paired_repeat_rows": len(pair_rows),
        "failure_count": len(failures),
        "elapsed_sec": time.perf_counter() - t0,
    }
    (outdir / f"exactK{args.target_k}_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    if failures:
        raise SystemExit(f"Exact-K aggregation had {len(failures)} failures")


if __name__ == "__main__":
    main()
