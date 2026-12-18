#!/usr/bin/env python3
"""Generate task024 high-correlation noise-sweep datasets.

Purpose
-------
Task024 tests whether the BC versus VG comparison changes with response noise
when the correlated-block design is held fixed.  It uses the original A1/A2
high-correlation master design as the parent feature matrix, true support,
coefficient vector, and train/validation/test split.  For each repeat, one
standard-normal noise direction is generated and reused across all requested
values of sigma:

    y_sigma = signal + sigma * z

This makes the sigma sweep paired by construction.  The generated datasets are
not intended to reproduce the old A1 and A2 response vectors exactly.  They are
a coherent new noise sweep with 0.15 and 0.45 included as reference noise
levels.

Typical Biowulf use
-------------------
    task_dir="/data/$USER/vg2bc_upload/bc_biowulftasks/bc261008_task024_highrho_noise_sweep"
    "$PYTHON_BIN" scripts/make_task024_data.py \
      --outdir "$task_dir" \
      --R 20 \
      --M-grid 30 \
      --sigma-grid 0.05,0.15,0.30,0.45,0.60
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import List

import numpy as np


def parse_int_list(text: str) -> List[int]:
    return [int(x) for x in str(text).replace(" ", "").split(",") if x]


def parse_float_list(text: str) -> List[float]:
    return [float(x) for x in str(text).replace(" ", "").split(",") if x]


def float_token(value: float) -> str:
    text = f"{float(value):.6g}"
    return text.replace("-", "m").replace(".", "p")


def standardize_train_apply(Xtr, Xva, Xte, eps=1e-8):
    mu = Xtr.mean(axis=0)
    sd = Xtr.std(axis=0, ddof=0)
    sd[~np.isfinite(sd)] = 1.0
    sd[sd < eps] = 1.0
    return (
        ((Xtr - mu) / sd).astype(np.float32),
        ((Xva - mu) / sd).astype(np.float32),
        ((Xte - mu) / sd).astype(np.float32),
        mu.astype(np.float32),
        sd.astype(np.float32),
    )


def standardize_y_train_apply(ytr, yva, yte, eps=1e-8):
    mu = float(ytr.mean())
    sd = float(ytr.std(ddof=0))
    if (not np.isfinite(sd)) or sd < eps:
        sd = 1.0
    return (
        ((ytr - mu) / sd).astype(np.float32),
        ((yva - mu) / sd).astype(np.float32),
        ((yte - mu) / sd).astype(np.float32),
        np.float32(mu),
        np.float32(sd),
    )


def take_first_repeats(array: np.ndarray, R: int) -> np.ndarray:
    array = np.asarray(array)
    if array.ndim >= 1 and array.shape[0] >= R:
        return array[:R]
    return array


def write_csv(path: Path, rows, fieldnames) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--parent-master", required=True)
    parser.add_argument("--dataset-label", default="HighRhoNoise")
    parser.add_argument("--R", type=int, default=20)
    parser.add_argument("--M-grid", default="30")
    parser.add_argument("--sigma-grid", default="0.05,0.15,0.30,0.45,0.60")
    parser.add_argument("--noise-seed", type=int, default=26100824)
    args = parser.parse_args()

    outdir = Path(args.outdir)
    data_dir = outdir / "data_inputs"
    table_dir = outdir / "tables"
    data_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    parent_master = Path(args.parent_master)
    if not parent_master.is_file():
        raise FileNotFoundError(
            f"Parent A1 master not found: {parent_master}\n"
            "Copy it back to Biowulf or pass --parent-master explicitly."
        )

    M_grid = parse_int_list(args.M_grid)
    sigma_grid = parse_float_list(args.sigma_grid)
    D = np.load(parent_master, allow_pickle=True)

    X_all = take_first_repeats(D["X_all"].astype(np.float32), args.R)
    R_parent, n_total, p = X_all.shape
    if args.R > R_parent:
        raise ValueError(f"Requested R={args.R}, but parent has only {R_parent} repeats.")

    beta = np.asarray(D["beta"], dtype=np.float32).reshape(-1)
    signal_all = (
        take_first_repeats(D["signal_all"].astype(np.float32), args.R)
        if "signal_all" in D.files
        else (X_all @ beta).astype(np.float32)
    )

    train_pool_indices = take_first_repeats(D["train_pool_indices"].astype(np.int64), args.R)
    valid_indices = take_first_repeats(D["valid_indices"].astype(np.int64), args.R)
    test_indices = take_first_repeats(D["test_indices"].astype(np.int64), args.R)

    n_train_pool = int(np.asarray(D["n_train_pool"]).item())
    n_valid = int(np.asarray(D["n_valid"]).item())
    n_test = int(np.asarray(D["n_test"]).item())
    if max(M_grid) > n_train_pool:
        raise ValueError(f"max(M_grid)={max(M_grid)} exceeds n_train_pool={n_train_pool}")

    active_idx_parent = take_first_repeats(D["active_idx"], args.R)
    active_blocks_parent = take_first_repeats(D["active_blocks"], args.R)
    active_idx = np.asarray(active_idx_parent, dtype=np.int64)
    active_blocks = np.asarray(active_blocks_parent, dtype=np.int64)
    block_id = np.asarray(D["block_id"], dtype=np.int64).reshape(-1)
    block_sizes = np.asarray(D["block_sizes"], dtype=np.int64).reshape(-1)
    rho_by_block = take_first_repeats(D["rho_by_block"].astype(np.float32), args.R)
    rho_between = float(np.asarray(D["rho_between"]).item())
    rho_low = float(np.asarray(D["rho_within_low"]).item()) if "rho_within_low" in D.files else float(np.min(rho_by_block))
    rho_high = float(np.asarray(D["rho_within_high"]).item()) if "rho_within_high" in D.files else float(np.max(rho_by_block))
    rho_mean = float(np.mean(rho_by_block))
    rho_nominal = round(0.5 * (rho_low + rho_high), 6)
    feature_names = np.asarray(D["feature_names"], dtype=object) if "feature_names" in D.files else np.asarray([f"x{j:03d}" for j in range(p)], dtype=object)

    rng = np.random.default_rng(int(args.noise_seed))
    noise_unit_all = rng.normal(size=(args.R, n_total)).astype(np.float32)

    rows = []
    print("task024 high-correlation noise sweep")
    print("parent_master:", parent_master)
    print("R:", args.R)
    print("M_grid:", M_grid)
    print("sigma_grid:", sigma_grid)
    print("rho_within_range:", (rho_low, rho_high))
    print("rho_between:", rho_between)
    print("rho_nominal:", rho_nominal)
    print("rho_mean_over_loaded_repeats:", rho_mean)
    print("active_idx_repeat0:", active_idx[0].tolist())
    print("beta_active_repeat0:", beta[active_idx[0]].tolist())

    for sigma in sigma_grid:
        y_all = signal_all + float(sigma) * noise_unit_all
        for M in M_grid:
            Xtr_all = np.empty((args.R, M, p), dtype=np.float32)
            ytr_all = np.empty((args.R, M), dtype=np.float32)
            Xva_all = np.empty((args.R, n_valid, p), dtype=np.float32)
            yva_all = np.empty((args.R, n_valid), dtype=np.float32)
            Xte_all = np.empty((args.R, n_test, p), dtype=np.float32)
            yte_all = np.empty((args.R, n_test), dtype=np.float32)
            tr_idx_all = np.empty((args.R, M), dtype=np.int64)
            xmu_all = np.empty((args.R, p), dtype=np.float32)
            xsd_all = np.empty((args.R, p), dtype=np.float32)
            ymu_all = np.empty(args.R, dtype=np.float32)
            ysd_all = np.empty(args.R, dtype=np.float32)

            for repeat in range(args.R):
                tr = train_pool_indices[repeat, :M]
                va = valid_indices[repeat]
                te = test_indices[repeat]

                Xtr, Xva, Xte, xmu, xsd = standardize_train_apply(
                    X_all[repeat, tr], X_all[repeat, va], X_all[repeat, te]
                )
                ytr, yva, yte, ymu, ysd = standardize_y_train_apply(
                    y_all[repeat, tr], y_all[repeat, va], y_all[repeat, te]
                )

                Xtr_all[repeat] = Xtr
                ytr_all[repeat] = ytr
                Xva_all[repeat] = Xva
                yva_all[repeat] = yva
                Xte_all[repeat] = Xte
                yte_all[repeat] = yte
                tr_idx_all[repeat] = tr
                xmu_all[repeat] = xmu
                xsd_all[repeat] = xsd
                ymu_all[repeat] = ymu
                ysd_all[repeat] = ysd

            stem = (
                f"task024_highrho_noise_sigma{float_token(sigma)}_R{args.R}_M{M}"
                f"_p{p}_K{active_idx.shape[1]}_seed{args.noise_seed}"
            )
            out_path = data_dir / f"{stem}.npz"
            np.savez_compressed(
                out_path,
                X=Xtr_all,
                y=ytr_all,
                Xvalid=Xva_all,
                yvalid=yva_all,
                Xtest=Xte_all,
                ytest=yte_all,
                X_train=Xtr_all,
                y_train=ytr_all,
                X_val=Xva_all,
                y_val=yva_all,
                X_test=Xte_all,
                y_test=yte_all,
                train_indices=tr_idx_all,
                valid_indices=valid_indices,
                test_indices=test_indices,
                train_pool_indices=train_pool_indices,
                X_mean_train=xmu_all,
                X_sd_train=xsd_all,
                y_mean_train=ymu_all,
                y_sd_train=ysd_all,
                beta=beta.astype(np.float32),
                alpha_true=beta.astype(np.float32),
                active_idx=active_idx,
                active_blocks=active_blocks,
                block_sizes=block_sizes,
                block_id=block_id,
                rho_by_block=rho_by_block,
                rho_between=np.float32(rho_between),
                rho_within_low=np.float32(rho_low),
                rho_within_high=np.float32(rho_high),
                rho_within_mean=np.float32(rho_mean),
                y_noise=np.float32(sigma),
                sigma=np.float32(sigma),
                feature_names=feature_names,
                dataset=np.array(args.dataset_label),
                R=np.int64(args.R),
                M=np.int64(M),
                n_train=np.int64(M),
                n_train_pool=np.int64(n_train_pool),
                n_valid=np.int64(n_valid),
                n_test=np.int64(n_test),
                n_total=np.int64(n_total),
                p=np.int64(p),
                K_true=np.int64(active_idx.shape[1]),
                parent_master=np.array(str(parent_master)),
                noise_seed=np.int64(args.noise_seed),
                paired_noise_design=np.array(
                    "The same unit noise vector is reused across sigma values within each repeat."
                ),
                preprocessing=np.array(
                    "For each sigma, M, and repeat, X and y are standardized using only the selected M training samples."
                ),
            )
            rows.append({
                "dataset": args.dataset_label,
                "M": int(M),
                "rho_within": f"{rho_nominal:.12g}",
                "rho_within_low": f"{rho_low:.12g}",
                "rho_within_high": f"{rho_high:.12g}",
                "sigma": f"{float(sigma):.12g}",
                "R": int(args.R),
                "npz": str(out_path),
            })
            print(f"saved {out_path}")

    manifest_path = table_dir / "task024_data_manifest.csv"
    write_csv(
        manifest_path,
        rows,
        ["dataset", "M", "rho_within", "rho_within_low", "rho_within_high", "sigma", "R", "npz"],
    )
    metadata = {
        "R": args.R,
        "M_grid": M_grid,
        "sigma_grid": sigma_grid,
        "dataset_label": args.dataset_label,
        "parent_master": str(parent_master),
        "noise_seed": args.noise_seed,
        "rho_within_low": rho_low,
        "rho_within_high": rho_high,
        "rho_within_nominal": rho_nominal,
        "rho_within_mean_loaded_repeats": rho_mean,
        "rho_between": rho_between,
        "p": int(p),
        "block_sizes": block_sizes.astype(int).tolist(),
        "active_idx_repeat0": active_idx[0].astype(int).tolist(),
        "active_blocks_repeat0": active_blocks[0].astype(int).tolist(),
        "beta_active_repeat0": beta[active_idx[0]].astype(float).tolist(),
        "paired_noise_design": "Same unit noise vector reused across sigma values within each repeat.",
    }
    (table_dir / "task024_data_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    print(f"saved manifest {manifest_path}")


if __name__ == "__main__":
    main()
