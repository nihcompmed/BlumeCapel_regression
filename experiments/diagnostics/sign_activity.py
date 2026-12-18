#!/usr/bin/env python3
"""Extract fixed-gamma BC p-coordinate anatomy from task021 path files."""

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


DEFAULT_TRUE_SUPPORT = np.array([39, 158, 267, 406], dtype=np.int64)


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


def gamma_label(x) -> str:
    v = to_float(x)
    if not math.isfinite(v):
        return str(x)
    return f"{v:g}"


def parse_gamma_grid(text: str | None) -> set[str] | None:
    if not text:
        return None
    return {gamma_label(x.strip()) for x in text.split(",") if x.strip()}


def resolve_path(path_text: str) -> Path:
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


def writer(path: Path, fields: Iterable[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    f = path.open("w", newline="")
    w = csv.DictWriter(f, fieldnames=list(fields), extrasaction="ignore")
    w.writeheader()
    return f, w


def take_repeat(array: np.ndarray, repeat: int) -> np.ndarray:
    array = np.asarray(array)
    if array.ndim >= 2:
        return np.asarray(array[repeat])
    return array


def load_truth(data_npz_text: str, repeat: int, cache: Dict[Tuple[str, int], Dict[str, object]]) -> Dict[str, object]:
    key = (data_npz_text, repeat)
    if key in cache:
        return cache[key]

    data_path = resolve_path(data_npz_text)
    if data_path.is_file():
        with np.load(data_path, allow_pickle=True) as z:
            active_idx = take_repeat(z["active_idx"], repeat).astype(np.int64).reshape(-1)
            block_id = np.asarray(z["block_id"], dtype=np.int64).reshape(-1)
            beta = np.asarray(z["beta"], dtype=np.float64).reshape(-1) if "beta" in z.files else np.full(block_id.shape, np.nan)
            active_blocks = (
                take_repeat(z["active_blocks"], repeat).astype(np.int64).reshape(-1)
                if "active_blocks" in z.files
                else np.asarray([block_id[int(j)] for j in active_idx], dtype=np.int64)
            )
    else:
        active_idx = DEFAULT_TRUE_SUPPORT.copy()
        block_id = np.arange(int(np.max(active_idx)) + 1, dtype=np.int64)
        beta = np.full(block_id.shape, np.nan)
        active_blocks = active_idx.copy()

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


def abs_rank(abs_eff: np.ndarray, feature_idx: int) -> int:
    order = np.argsort(-abs_eff)
    rank = np.empty_like(order)
    rank[order] = np.arange(1, len(order) + 1)
    return int(rank[int(feature_idx)])


def feature_row(
    base: Dict[str, object],
    feature_idx: int,
    m: np.ndarray,
    p: np.ndarray,
    q: np.ndarray,
    w: np.ndarray,
    eff: np.ndarray,
    truth: Dict[str, object],
) -> Dict[str, object]:
    feature_idx = int(feature_idx)
    block_id = truth["block_id"]
    beta = truth["beta"]
    abs_eff = np.abs(eff)
    p_i = float(p[feature_idx])
    q_i = float(q[feature_idx])
    out = {
        **base,
        "feature_idx": feature_idx,
        "feature_block": int(block_id[feature_idx]) if feature_idx < len(block_id) else "",
        "is_active": int(feature_idx in truth["active_set"]),
        "is_active_block": int(
            feature_idx < len(block_id) and int(block_id[feature_idx]) in truth["active_block_set"]
        ),
        "beta_true": float(beta[feature_idx]) if feature_idx < len(beta) else "",
        "m": float(m[feature_idx]),
        "p": p_i,
        "q": q_i,
        "abs_q": abs(q_i),
        "w": float(w[feature_idx]),
        "eff": float(eff[feature_idx]),
        "abs_eff": float(abs_eff[feature_idx]),
        "abs_eff_rank": abs_rank(abs_eff, feature_idx),
        "sign_uncertainty": float(4.0 * p_i * (1.0 - p_i)),
    }
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tag", default="bc_p_anatomy_by_gamma")
    parser.add_argument("--gamma-grid", default="0.25,1.0,3.0,7.0,8.0,9.0,12.0,15.0")
    parser.add_argument("--method", default="bc_full")
    args = parser.parse_args()

    t0 = time.time()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    gamma_keep = parse_gamma_grid(args.gamma_grid)

    with args.input_csv.open() as f:
        rows = [
            r for r in csv.DictReader(f)
            if r.get("method") == args.method
            and (gamma_keep is None or gamma_label(r.get("gamma_bc_old", "")) in gamma_keep)
        ]
    rows.sort(key=lambda r: (r.get("output", ""), to_int(r.get("checkpoint_index"))))

    by_output: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_output[row["output"]].append(row)

    fields = [
        "tag", "dataset", "M", "repeat", "path_seed", "direction",
        "gamma_bc_old", "gamma_reported", "checkpoint_index", "selection_scope",
        "row_type", "selected_rank", "active_rank", "K", "support_truncated",
        "feature_idx", "feature_block", "is_active", "is_active_block", "beta_true",
        "m", "p", "q", "abs_q", "w", "eff", "abs_eff", "abs_eff_rank", "sign_uncertainty",
        "test_hard_err", "block_f1", "exact_f1",
    ]
    out_handle, out_writer = writer(args.output_dir / f"{args.tag}_rows.csv", fields)
    failures = []
    truth_cache: Dict[Tuple[str, int], Dict[str, object]] = {}
    out_count = 0

    for file_i, (output_text, group) in enumerate(by_output.items(), start=1):
        output = resolve_path(output_text)
        if not output.is_file():
            failures.append({"output": output_text, "error": "missing_output"})
            continue
        try:
            with np.load(output, allow_pickle=True) as npz:
                for row in group:
                    idx = to_int(row.get("checkpoint_index"))
                    repeat = to_int(row.get("repeat"))
                    truth = load_truth(row.get("data_npz", ""), repeat, truth_cache)
                    m = np.asarray(npz["m"][idx], dtype=np.float64)
                    p = np.asarray(npz["p"][idx], dtype=np.float64)
                    w = np.asarray(npz["w"][idx], dtype=np.float64)
                    q = 2.0 * p - 1.0
                    eff = m * w * q
                    support = np.asarray(npz["support_idx"][idx], dtype=np.int64)
                    k = to_int(row.get("K"))
                    support_take = min(k, len(support))
                    support_truncated = int(k > len(support))
                    support_map = {
                        int(feature_idx): rank
                        for rank, feature_idx in enumerate(support[:support_take], start=1)
                        if int(feature_idx) >= 0
                    }
                    base = {
                        "tag": args.tag,
                        "dataset": row.get("dataset", ""),
                        "M": row.get("M", ""),
                        "repeat": row.get("repeat", ""),
                        "path_seed": row.get("path_seed", ""),
                        "direction": row.get("direction", ""),
                        "gamma_bc_old": gamma_label(row.get("gamma_bc_old", "")),
                        "gamma_reported": row.get("gamma_reported", ""),
                        "checkpoint_index": idx,
                        "selection_scope": row.get("selection_scope", ""),
                        "K": k,
                        "support_truncated": support_truncated,
                        "test_hard_err": row.get("test_hard_err", ""),
                        "block_f1": row.get("block_f1", ""),
                        "exact_f1": row.get("exact_f1", ""),
                    }
                    for rank, feature_idx in enumerate(support[:support_take], start=1):
                        feature_idx = int(feature_idx)
                        if feature_idx < 0:
                            continue
                        out = feature_row(base, feature_idx, m, p, q, w, eff, truth)
                        out.update({"row_type": "selected", "selected_rank": rank, "active_rank": ""})
                        out_writer.writerow(out)
                        out_count += 1

                    for active_rank, feature_idx in enumerate(truth["active_idx"], start=1):
                        feature_idx = int(feature_idx)
                        if feature_idx < 0 or feature_idx >= len(m):
                            continue
                        out = feature_row(base, feature_idx, m, p, q, w, eff, truth)
                        out.update({
                            "row_type": "true",
                            "selected_rank": support_map.get(feature_idx, ""),
                            "active_rank": active_rank,
                        })
                        out_writer.writerow(out)
                        out_count += 1
        except Exception as e:
            failures.append({"output": str(output), "error": repr(e)})

        if file_i % 100 == 0:
            print(f"processed files {file_i}/{len(by_output)}", flush=True)

    out_handle.close()
    if failures:
        f, w = writer(args.output_dir / f"{args.tag}_failures.csv", ["output", "error"])
        for failure in failures:
            w.writerow(failure)
        f.close()

    with (args.output_dir / f"{args.tag}_summary.json").open("w") as f:
        json.dump({
            "tag": args.tag,
            "input_csv": str(args.input_csv),
            "input_rows_after_filtering": len(rows),
            "output_files": len(by_output),
            "output_rows": out_count,
            "failure_count": len(failures),
            "gamma_grid": sorted(gamma_keep) if gamma_keep is not None else None,
            "elapsed_sec": time.time() - t0,
        }, f, indent=2, sort_keys=True)
    print(f"done input_rows={len(rows)} files={len(by_output)} output_rows={out_count} failures={len(failures)} elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
