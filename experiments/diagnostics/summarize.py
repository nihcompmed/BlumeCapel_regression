#!/usr/bin/env python3
"""Aggregate task021 path NPZ files into compact CSV diagnostics.

The production NPZ files are intentionally large because they keep dense
latent trajectories.  This script reads one NPZ at a time and writes compact
tables that are practical to copy back from Biowulf.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np


BC_METHODS = {"bc_full", "bc_no_sign_entropy", "bc_vg_variance"}
METHOD_ORDER = ["bc_full", "bc_no_sign_entropy", "bc_vg_variance", "vg"]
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
BASE_KEYS = ["tag", "dataset", "M", "method", "repeat", "path_seed", "direction", "stem"]
SUMMARY_EXTRA_KEYS = [
    "checkpoint_index", "selection_scope", "p_dim", "n_eval", "varcorr_frac",
    "eff_l1", "eff_l2", "eff_abs_max", "n_m_gt_0p5", "n_abs_eff_gt_1e_minus_6",
    "weighted_abs_q", "weighted_sign_uncertainty", "raw_sign_entropy",
    "mean_p", "mean_w", "mean_abs_v", "support_truncated",
    "data_npz", "output",
]
SUMMARY_KEYS = BASE_KEYS + SCALAR_KEYS + SUMMARY_EXTRA_KEYS
SUPPORT_KEYS = [
    "tag", "dataset", "M", "method", "repeat", "path_seed", "direction",
    "selection_scope", "checkpoint_index", "gamma_reported", "gamma_bc_old",
    "K", "support_truncated", "selected_rank", "feature_idx", "feature_block",
    "is_active", "is_active_block", "beta_true", "m", "p", "q", "w", "v",
    "eff", "abs_eff", "abs_eff_rank", "sign_uncertainty",
]
TRUE_KEYS = [
    "tag", "dataset", "M", "method", "repeat", "path_seed", "direction",
    "selection_scope", "checkpoint_index", "gamma_reported", "gamma_bc_old",
    "active_rank", "feature_idx", "feature_block", "beta_true",
    "selected_rank", "selected_top80", "m", "p", "q", "w", "v", "eff",
    "abs_eff", "abs_eff_rank", "sign_uncertainty",
]
PAIR_KEYS = [
    "tag", "dataset", "M", "repeat", "path_seed", "direction",
]
PAIR_METRICS = [
    "val_hard_err", "test_hard_err", "train_hard_err", "K", "K_soft",
    "exact_f1", "block_f1", "sum_m", "sum_abs_mq", "weighted_abs_q",
    "weighted_sign_uncertainty", "raw_sign_entropy", "varcorr_frac",
    "gamma_reported", "gamma_bc_old",
]


def as_int(value) -> int:
    return int(np.asarray(value).item())


def as_float(value) -> float:
    return float(np.asarray(value).item())


def csv_value(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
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


def take_repeat(array: np.ndarray, repeat: int) -> np.ndarray:
    array = np.asarray(array)
    if array.ndim >= 2:
        return np.asarray(array[repeat])
    return array


def load_truth(data_npz: Path, repeat: int, cache: Dict[Tuple[str, int], Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    key = (str(data_npz), int(repeat))
    if key in cache:
        return cache[key]
    data = np.load(data_npz, allow_pickle=True)
    active_idx = take_repeat(data["active_idx"], repeat).astype(np.int64).reshape(-1)
    block_id = np.asarray(data["block_id"], dtype=np.int64).reshape(-1)
    beta = np.asarray(data["beta"], dtype=np.float64).reshape(-1) if "beta" in data.files else np.full(block_id.shape, np.nan)
    active_blocks = (
        take_repeat(data["active_blocks"], repeat).astype(np.int64).reshape(-1)
        if "active_blocks" in data.files
        else np.asarray([block_id[int(j)] for j in active_idx], dtype=np.int64)
    )
    truth = {
        "active_idx": active_idx,
        "active_set": set(int(x) for x in active_idx),
        "active_blocks": active_blocks,
        "active_block_set": set(int(x) for x in active_blocks),
        "block_id": block_id,
        "beta": beta,
    }
    cache[key] = truth
    return truth


def scalar_at(npz, key: str, idx: int):
    if key not in npz:
        return np.nan
    return np.asarray(npz[key])[idx].item()


def materialize_path_npz(npz) -> Dict[str, np.ndarray]:
    return {key: np.asarray(npz[key]) for key in npz.files if key != "meta_json"}


def latent_at(npz, method: str, idx: int):
    m = np.asarray(npz["m"][idx], dtype=np.float64)
    if method in BC_METHODS:
        p = np.asarray(npz["p"][idx], dtype=np.float64)
        w = np.asarray(npz["w"][idx], dtype=np.float64)
        q = 2.0 * p - 1.0
        eff = w * m * q
        v = np.full_like(m, np.nan)
    else:
        p = np.full_like(m, np.nan)
        q = np.ones_like(m)
        w = np.full_like(m, np.nan)
        v = np.asarray(npz["v"][idx], dtype=np.float64)
        eff = v * m
    return m, p, q, w, v, eff


def latent_summary(npz, method: str, idx: int) -> Dict[str, float]:
    m, p, q, w, v, eff = latent_at(npz, method, idx)
    abs_eff = np.abs(eff)
    sum_m = float(np.sum(m))
    eps = 1e-12
    if method in BC_METHODS:
        sign_uncertainty = 4.0 * p * (1.0 - p)
        raw_sign_entropy = -float(np.sum(m * (p * np.log(p + eps) + (1.0 - p) * np.log(1.0 - p + eps))))
        weighted_abs_q = float(np.sum(m * np.abs(q)) / max(sum_m, eps))
        weighted_sign_uncertainty = float(np.sum(m * sign_uncertainty) / max(sum_m, eps))
        mean_p = float(np.mean(p))
        mean_w = float(np.mean(w))
        mean_abs_v = np.nan
    else:
        weighted_abs_q = 1.0
        weighted_sign_uncertainty = 0.0
        raw_sign_entropy = 0.0
        mean_p = np.nan
        mean_w = np.nan
        mean_abs_v = float(np.mean(np.abs(v)))
    rss = float(scalar_at(npz, "rss", idx))
    varcorr = float(scalar_at(npz, "varcorr", idx))
    return {
        "p_dim": int(m.shape[0]),
        "varcorr_frac": varcorr / max(rss + varcorr, eps),
        "eff_l1": float(np.sum(abs_eff)),
        "eff_l2": float(np.sqrt(np.sum(eff * eff))),
        "eff_abs_max": float(np.max(abs_eff)),
        "n_m_gt_0p5": int(np.sum(m > 0.5)),
        "n_abs_eff_gt_1e_minus_6": int(np.sum(abs_eff > 1e-6)),
        "weighted_abs_q": weighted_abs_q,
        "weighted_sign_uncertainty": weighted_sign_uncertainty,
        "raw_sign_entropy": raw_sign_entropy,
        "mean_p": mean_p,
        "mean_w": mean_w,
        "mean_abs_v": mean_abs_v,
    }


def summary_row(row: Dict[str, str], npz, idx: int, scope: str) -> Dict[str, object]:
    method = row["method"]
    out = {key: row.get(key, "") for key in BASE_KEYS}
    for key in SCALAR_KEYS:
        out[key] = scalar_at(npz, key, idx)
    out.update(latent_summary(npz, method, idx))
    out["checkpoint_index"] = int(idx)
    out["selection_scope"] = scope
    out["n_eval"] = int(len(np.asarray(npz["K"])))
    support_width = int(np.asarray(npz["support_idx"]).shape[1]) if "support_idx" in npz else 0
    out["support_truncated"] = int(as_int(out["K"]) > support_width)
    out["data_npz"] = row.get("data_npz", "")
    out["output"] = row.get("output", "")
    return {key: csv_value(out.get(key, "")) for key in SUMMARY_KEYS}


def best_indices_by_gamma(npz) -> Iterable[Tuple[int, int]]:
    gamma_idx = np.asarray(npz["gamma_idx"], dtype=np.int64)
    val = np.asarray(npz["val_hard_err"], dtype=np.float64)
    for g in sorted(set(int(x) for x in gamma_idx)):
        where = np.flatnonzero(gamma_idx == g)
        best = where[int(np.argmin(val[where]))]
        yield g, int(best)


def last_indices_by_gamma(npz) -> Iterable[Tuple[int, int]]:
    gamma_idx = np.asarray(npz["gamma_idx"], dtype=np.int64)
    for g in sorted(set(int(x) for x in gamma_idx)):
        where = np.flatnonzero(gamma_idx == g)
        yield g, int(where[-1])


def support_rank_map(support_row: np.ndarray, k: int) -> Dict[int, int]:
    ranks = {}
    for rank, feature_idx in enumerate(support_row[:k], start=1):
        feature_idx = int(feature_idx)
        if feature_idx >= 0:
            ranks[feature_idx] = rank
    return ranks


def abs_rank(abs_eff: np.ndarray, feature_idx: int) -> int:
    return int(np.sum(abs_eff > abs_eff[int(feature_idx)]) + 1)


def feature_values(
    feature_idx: int,
    m: np.ndarray,
    p: np.ndarray,
    q: np.ndarray,
    w: np.ndarray,
    v: np.ndarray,
    eff: np.ndarray,
) -> Dict[str, object]:
    j = int(feature_idx)
    sign_uncertainty = 4.0 * p[j] * (1.0 - p[j]) if not np.isnan(p[j]) else 0.0
    return {
        "m": m[j],
        "p": p[j],
        "q": q[j],
        "w": w[j],
        "v": v[j],
        "eff": eff[j],
        "abs_eff": abs(eff[j]),
        "sign_uncertainty": sign_uncertainty,
    }


def write_anatomy_rows(
    row: Dict[str, str],
    npz,
    idx: int,
    scope: str,
    truth: Dict[str, object],
    support_writer,
    true_writer,
) -> None:
    method = row["method"]
    m, p, q, w, v, eff = latent_at(npz, method, idx)
    abs_eff = np.abs(eff)
    support = np.asarray(npz["support_idx"][idx], dtype=np.int64)
    k = int(scalar_at(npz, "K", idx))
    support_take = min(k, len(support))
    support_map = support_rank_map(support, support_take)
    support_truncated = int(k > len(support))
    block_id = truth["block_id"]
    beta = truth["beta"]
    active_set = truth["active_set"]
    active_block_set = truth["active_block_set"]
    common = {
        "tag": row.get("tag", ""),
        "dataset": row["dataset"],
        "M": row["M"],
        "method": method,
        "repeat": row["repeat"],
        "path_seed": row["path_seed"],
        "direction": row["direction"],
        "selection_scope": scope,
        "checkpoint_index": int(idx),
        "gamma_reported": scalar_at(npz, "gamma_reported", idx),
        "gamma_bc_old": scalar_at(npz, "gamma_bc_old", idx),
        "K": k,
        "support_truncated": support_truncated,
    }
    for rank, feature_idx in enumerate(support[:support_take], start=1):
        feature_idx = int(feature_idx)
        if feature_idx < 0:
            continue
        values = feature_values(feature_idx, m, p, q, w, v, eff)
        out = {
            **common,
            "selected_rank": rank,
            "feature_idx": feature_idx,
            "feature_block": int(block_id[feature_idx]),
            "is_active": int(feature_idx in active_set),
            "is_active_block": int(int(block_id[feature_idx]) in active_block_set),
            "beta_true": float(beta[feature_idx]) if feature_idx < len(beta) else np.nan,
            "abs_eff_rank": abs_rank(abs_eff, feature_idx),
            **values,
        }
        support_writer.writerow({key: csv_value(out.get(key, "")) for key in SUPPORT_KEYS})

    for active_rank, feature_idx in enumerate(truth["active_idx"], start=1):
        feature_idx = int(feature_idx)
        values = feature_values(feature_idx, m, p, q, w, v, eff)
        out = {
            **common,
            "active_rank": active_rank,
            "feature_idx": feature_idx,
            "feature_block": int(block_id[feature_idx]),
            "beta_true": float(beta[feature_idx]) if feature_idx < len(beta) else np.nan,
            "selected_rank": support_map.get(feature_idx, ""),
            "selected_top80": int(feature_idx in support_map),
            "abs_eff_rank": abs_rank(abs_eff, feature_idx),
            **values,
        }
        true_writer.writerow({key: csv_value(out.get(key, "")) for key in TRUE_KEYS})


def pair_rows(path_best_rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    groups: Dict[Tuple[object, ...], Dict[str, Dict[str, object]]] = {}
    for row in path_best_rows:
        key = (row["tag"], row["dataset"], row["M"], row["repeat"], row["path_seed"], row["direction"])
        groups.setdefault(key, {})[str(row["method"])] = row

    out_rows = []
    for key, by_method in sorted(groups.items()):
        out = dict(zip(PAIR_KEYS, key))
        out["method_count"] = len(by_method)
        for method in METHOD_ORDER:
            method_row = by_method.get(method)
            for metric in PAIR_METRICS:
                out[f"{method}__{metric}"] = method_row.get(metric, "") if method_row else ""
        comparisons = [
            ("bc_full", "vg"),
            ("bc_no_sign_entropy", "bc_full"),
            ("bc_vg_variance", "bc_full"),
            ("bc_vg_variance", "bc_no_sign_entropy"),
        ]
        for left, right in comparisons:
            if left not in by_method or right not in by_method:
                continue
            for metric in ["val_hard_err", "test_hard_err", "exact_f1", "block_f1", "K", "sum_m", "weighted_sign_uncertainty"]:
                out[f"{left}_minus_{right}__{metric}"] = (
                    float(by_method[left][metric]) - float(by_method[right][metric])
                )
        out_rows.append({k: csv_value(v) for k, v in out.items()})
    return out_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-paths", type=int, default=0)
    parser.add_argument("--progress-every", type=int, default=100)
    parser.add_argument("--skip-anatomy", action="store_true")
    parser.add_argument("--skip-gamma-last", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    manifest = Path(args.manifest)
    outdir = Path(args.output_dir)
    rows = read_manifest(manifest)
    if args.max_paths:
        rows = rows[: int(args.max_paths)]

    path_best_handle, path_best_writer = open_writer(outdir / "path_best.csv", SUMMARY_KEYS)
    gamma_best_handle, gamma_best_writer = open_writer(outdir / "gamma_best.csv", SUMMARY_KEYS)
    gamma_last_handle = gamma_last_writer = None
    if not args.skip_gamma_last:
        gamma_last_handle, gamma_last_writer = open_writer(outdir / "gamma_last.csv", SUMMARY_KEYS)
    support_handle = support_writer = true_handle = true_writer = None
    if not args.skip_anatomy:
        support_handle, support_writer = open_writer(outdir / "selected_support_anatomy.csv", SUPPORT_KEYS)
        true_handle, true_writer = open_writer(outdir / "true_feature_anatomy.csv", TRUE_KEYS)

    truth_cache: Dict[Tuple[str, int], Dict[str, np.ndarray]] = {}
    path_best_rows: List[Dict[str, object]] = []
    failures = []

    try:
        for i, row in enumerate(rows, start=1):
            output = Path(row["output"])
            if not output.is_file():
                failures.append({"row": i, "output": str(output), "error": "missing_output"})
                continue
            try:
                with np.load(output, allow_pickle=True) as npz_raw:
                    npz = materialize_path_npz(npz_raw)
                    val = np.asarray(npz["val_hard_err"], dtype=np.float64)
                    best_idx = int(np.argmin(val))
                    best = summary_row(row, npz, best_idx, "path_best")
                    path_best_writer.writerow(best)
                    path_best_rows.append(best)

                    for _, idx in best_indices_by_gamma(npz):
                        gamma_best_writer.writerow(summary_row(row, npz, idx, "gamma_best"))
                    if gamma_last_writer is not None:
                        for _, idx in last_indices_by_gamma(npz):
                            gamma_last_writer.writerow(summary_row(row, npz, idx, "gamma_last"))

                    if support_writer is not None and true_writer is not None:
                        truth = load_truth(Path(row["data_npz"]), int(row["repeat"]), truth_cache)
                        write_anatomy_rows(row, npz, best_idx, "path_best", truth, support_writer, true_writer)
            except Exception as exc:  # keep aggregating; report failures at the end
                failures.append({"row": i, "output": str(output), "error": repr(exc)})
            if args.progress_every and (i % int(args.progress_every) == 0 or i == len(rows)):
                elapsed = time.perf_counter() - t0
                print(f"processed {i}/{len(rows)} paths elapsed_sec={elapsed:.1f}", flush=True)
    finally:
        path_best_handle.close()
        gamma_best_handle.close()
        if gamma_last_handle is not None:
            gamma_last_handle.close()
        if support_handle is not None:
            support_handle.close()
        if true_handle is not None:
            true_handle.close()

    pair_out = pair_rows(path_best_rows)
    pair_keys = PAIR_KEYS + ["method_count"]
    for method in METHOD_ORDER:
        pair_keys.extend([f"{method}__{metric}" for metric in PAIR_METRICS])
    for left, right in [
        ("bc_full", "vg"),
        ("bc_no_sign_entropy", "bc_full"),
        ("bc_vg_variance", "bc_full"),
        ("bc_vg_variance", "bc_no_sign_entropy"),
    ]:
        pair_keys.extend([
            f"{left}_minus_{right}__{metric}"
            for metric in ["val_hard_err", "test_hard_err", "exact_f1", "block_f1", "K", "sum_m", "weighted_sign_uncertainty"]
        ])
    pair_handle, pair_writer = open_writer(outdir / "paired_path_best.csv", pair_keys)
    try:
        for row in pair_out:
            pair_writer.writerow(row)
    finally:
        pair_handle.close()

    if failures:
        fail_handle, fail_writer = open_writer(outdir / "aggregation_failures.csv", ["row", "output", "error"])
        try:
            for row in failures:
                fail_writer.writerow(row)
        finally:
            fail_handle.close()

    manifest_summary = {
        "manifest": str(manifest),
        "output_dir": str(outdir),
        "input_paths": len(rows),
        "path_best_rows": len(path_best_rows),
        "paired_rows": len(pair_out),
        "failure_count": len(failures),
        "elapsed_sec": time.perf_counter() - t0,
        "tables": {
            "path_best": str(outdir / "path_best.csv"),
            "gamma_best": str(outdir / "gamma_best.csv"),
            "gamma_last": "" if args.skip_gamma_last else str(outdir / "gamma_last.csv"),
            "paired_path_best": str(outdir / "paired_path_best.csv"),
            "selected_support_anatomy": "" if args.skip_anatomy else str(outdir / "selected_support_anatomy.csv"),
            "true_feature_anatomy": "" if args.skip_anatomy else str(outdir / "true_feature_anatomy.csv"),
        },
    }
    (outdir / "aggregation_summary.json").write_text(json.dumps(manifest_summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest_summary, indent=2, sort_keys=True), flush=True)
    if failures:
        raise SystemExit(f"Aggregation finished with {len(failures)} failed paths; see aggregation_failures.csv")


if __name__ == "__main__":
    main()
