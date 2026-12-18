#!/usr/bin/env python3
"""Generate task022 constant-rho synthetic datasets.

This preserves the A1/A2 block structure but replaces the original
rho_within ~ Uniform(0.88, 0.97) draw by fixed rho values.  For each repeat,
the same latent Gaussian draws, split permutation, and noise vector are reused
across all rho and sigma conditions.
"""

from __future__ import annotations

import argparse
import csv
import json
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


def make_block_ids(block_sizes: List[int]) -> np.ndarray:
    out = []
    for block, size in enumerate(block_sizes):
        out.extend([block] * int(size))
    return np.asarray(out, dtype=np.int64)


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


def make_latents(seed: int, repeat: int, n_total: int, block_sizes: List[int]):
    rng = np.random.default_rng(int(seed) + 1000 * int(repeat))
    g = rng.normal(size=(n_total, 1))
    z_by_block = [rng.normal(size=(n_total, 1)) for _ in block_sizes]
    e_by_block = [rng.normal(size=(n_total, int(size))) for size in block_sizes]
    noise_unit = rng.normal(size=n_total)
    perm = rng.permutation(n_total)
    return g, z_by_block, e_by_block, noise_unit, perm


def make_X_from_latents(g, z_by_block, e_by_block, rho_within: float, rho_between: float) -> np.ndarray:
    if rho_within <= rho_between:
        raise ValueError(f"Need rho_within > rho_between, got {rho_within} <= {rho_between}")
    if rho_within >= 1.0:
        raise ValueError(f"Need rho_within < 1, got {rho_within}")

    blocks = []
    for z, e in zip(z_by_block, e_by_block):
        block = (
            np.sqrt(rho_between) * g
            + np.sqrt(rho_within - rho_between) * z
            + np.sqrt(1.0 - rho_within) * e
        )
        blocks.append(block)
    X = np.concatenate(blocks, axis=1)
    X -= X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, ddof=0, keepdims=True)
    sd[sd < 1e-12] = 1.0
    X /= sd
    return X.astype(np.float32)


def active_blocks_for(active_idx: np.ndarray, block_sizes: List[int]) -> np.ndarray:
    block_ends = np.cumsum(block_sizes)
    block_starts = np.r_[0, block_ends[:-1]]
    blocks = []
    for feature in active_idx:
        block = int(np.where((feature >= block_starts) & (feature < block_ends))[0][0])
        blocks.append(block)
    return np.asarray(blocks, dtype=np.int64)


def dataset_label_for_sigma(sigma: float) -> str:
    if abs(float(sigma) - 0.15) < 1e-10:
        return "A1rho"
    if abs(float(sigma) - 0.45) < 1e-10:
        return "A2rho"
    return f"sigma{float_token(sigma)}"


def write_csv(path: Path, rows, fieldnames) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--R", type=int, default=20)
    parser.add_argument("--n-total", type=int, default=1000)
    parser.add_argument("--n-train-pool", type=int, default=500)
    parser.add_argument("--n-valid", type=int, default=250)
    parser.add_argument("--n-test", type=int, default=250)
    parser.add_argument("--M-grid", default="40")
    parser.add_argument("--rho-grid", default="0.10,0.30,0.50,0.70,0.80,0.90,0.95")
    parser.add_argument("--sigma-grid", default="0.15,0.45")
    parser.add_argument("--p", type=int, default=600)
    parser.add_argument("--block-sizes", default="99,108,120,133,140")
    parser.add_argument("--active-idx", default="39,158,267,406")
    parser.add_argument("--alpha-active", default="0.9,-0.7,0.6,-0.8")
    parser.add_argument("--rho-between", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=26100222)
    args = parser.parse_args()

    if args.n_train_pool + args.n_valid + args.n_test != args.n_total:
        raise ValueError("n_train_pool + n_valid + n_test must equal n_total")

    outdir = Path(args.outdir)
    data_dir = outdir / "data_inputs"
    table_dir = outdir / "tables"
    data_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    M_grid = parse_int_list(args.M_grid)
    rho_grid = parse_float_list(args.rho_grid)
    sigma_grid = parse_float_list(args.sigma_grid)
    block_sizes = parse_int_list(args.block_sizes)
    active_idx = np.asarray(parse_int_list(args.active_idx), dtype=np.int64)
    alpha_active = np.asarray(parse_float_list(args.alpha_active), dtype=np.float64)
    if len(active_idx) != len(alpha_active):
        raise ValueError("active_idx and alpha_active must have the same length")
    if sum(block_sizes) != int(args.p):
        raise ValueError("sum(block_sizes) must equal p")
    if max(M_grid) > int(args.n_train_pool):
        raise ValueError("M cannot exceed n_train_pool")

    block_id = make_block_ids(block_sizes)
    active_blocks = active_blocks_for(active_idx, block_sizes)
    alpha = np.zeros(int(args.p), dtype=np.float64)
    alpha[active_idx] = alpha_active
    feature_names = np.asarray([f"x{j:03d}" for j in range(int(args.p))], dtype=object)

    rows = []
    print("task022 constant-rho synthetic design")
    print("R:", args.R)
    print("M_grid:", M_grid)
    print("rho_grid:", rho_grid)
    print("sigma_grid:", sigma_grid)
    print("rho_between:", args.rho_between)
    print("alpha_active:", alpha[active_idx])

    for rho_within in rho_grid:
        for sigma in sigma_grid:
            dataset = dataset_label_for_sigma(sigma)
            for M in M_grid:
                Xtr_all = np.empty((args.R, M, args.p), dtype=np.float32)
                ytr_all = np.empty((args.R, M), dtype=np.float32)
                Xva_all = np.empty((args.R, args.n_valid, args.p), dtype=np.float32)
                yva_all = np.empty((args.R, args.n_valid), dtype=np.float32)
                Xte_all = np.empty((args.R, args.n_test, args.p), dtype=np.float32)
                yte_all = np.empty((args.R, args.n_test), dtype=np.float32)
                tr_idx_all = np.empty((args.R, M), dtype=np.int64)
                va_idx_all = np.empty((args.R, args.n_valid), dtype=np.int64)
                te_idx_all = np.empty((args.R, args.n_test), dtype=np.int64)
                train_pool_indices = np.empty((args.R, args.n_train_pool), dtype=np.int64)
                xmu_all = np.empty((args.R, args.p), dtype=np.float32)
                xsd_all = np.empty((args.R, args.p), dtype=np.float32)
                ymu_all = np.empty(args.R, dtype=np.float32)
                ysd_all = np.empty(args.R, dtype=np.float32)

                for repeat in range(args.R):
                    g, z_by_block, e_by_block, noise_unit, perm = make_latents(
                        args.seed, repeat, args.n_total, block_sizes
                    )
                    X = make_X_from_latents(g, z_by_block, e_by_block, rho_within, args.rho_between)
                    signal = X @ alpha
                    y = signal + float(sigma) * noise_unit

                    train_pool = perm[: args.n_train_pool]
                    valid = perm[args.n_train_pool : args.n_train_pool + args.n_valid]
                    test = perm[args.n_train_pool + args.n_valid :]
                    train = train_pool[:M]

                    Xtr, Xva, Xte, xmu, xsd = standardize_train_apply(X[train], X[valid], X[test])
                    ytr, yva, yte, ymu, ysd = standardize_y_train_apply(y[train], y[valid], y[test])

                    Xtr_all[repeat] = Xtr
                    ytr_all[repeat] = ytr
                    Xva_all[repeat] = Xva
                    yva_all[repeat] = yva
                    Xte_all[repeat] = Xte
                    yte_all[repeat] = yte
                    tr_idx_all[repeat] = train.astype(np.int64)
                    va_idx_all[repeat] = valid.astype(np.int64)
                    te_idx_all[repeat] = test.astype(np.int64)
                    train_pool_indices[repeat] = train_pool.astype(np.int64)
                    xmu_all[repeat] = xmu
                    xsd_all[repeat] = xsd
                    ymu_all[repeat] = ymu
                    ysd_all[repeat] = ysd

                stem = (
                    f"task022_constRho_rho{float_token(rho_within)}_sigma{float_token(sigma)}"
                    f"_R{args.R}_M{M}_p{args.p}_K{len(active_idx)}_seed{args.seed}"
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
                    valid_indices=va_idx_all,
                    test_indices=te_idx_all,
                    train_pool_indices=train_pool_indices,
                    X_mean_train=xmu_all,
                    X_sd_train=xsd_all,
                    y_mean_train=ymu_all,
                    y_sd_train=ysd_all,
                    beta=alpha.astype(np.float32),
                    alpha_true=alpha.astype(np.float32),
                    active_idx=np.tile(active_idx[None, :], (args.R, 1)),
                    active_blocks=np.tile(active_blocks[None, :], (args.R, 1)),
                    block_sizes=np.asarray(block_sizes, dtype=np.int64),
                    block_id=block_id,
                    rho_by_block=np.full((args.R, len(block_sizes)), float(rho_within), dtype=np.float32),
                    rho_within=np.float32(rho_within),
                    rho_between=np.float32(args.rho_between),
                    y_noise=np.float32(sigma),
                    sigma=np.float32(sigma),
                    feature_names=feature_names,
                    dataset=np.array(dataset),
                    R=np.int64(args.R),
                    M=np.int64(M),
                    n_train=np.int64(M),
                    n_train_pool=np.int64(args.n_train_pool),
                    n_valid=np.int64(args.n_valid),
                    n_test=np.int64(args.n_test),
                    n_total=np.int64(args.n_total),
                    p=np.int64(args.p),
                    K_true=np.int64(len(active_idx)),
                    seed=np.int64(args.seed),
                    paired_design=np.array(
                        "For each repeat, latent g/z/e draws, split permutation, and unit noise are reused across rho and sigma conditions."
                    ),
                    preprocessing=np.array(
                        "For each condition and repeat, X and y are standardized using only the selected M training samples."
                    ),
                )
                rows.append({
                    "dataset": dataset,
                    "M": int(M),
                    "rho_within": f"{float(rho_within):.12g}",
                    "sigma": f"{float(sigma):.12g}",
                    "R": int(args.R),
                    "npz": str(out_path),
                })
                print(f"saved {out_path}")

    fieldnames = ["dataset", "M", "rho_within", "sigma", "R", "npz"]
    manifest_path = table_dir / "task022_data_manifest.csv"
    write_csv(manifest_path, rows, fieldnames)
    metadata = {
        "R": args.R,
        "n_total": args.n_total,
        "n_train_pool": args.n_train_pool,
        "n_valid": args.n_valid,
        "n_test": args.n_test,
        "M_grid": M_grid,
        "rho_grid": rho_grid,
        "sigma_grid": sigma_grid,
        "rho_between": args.rho_between,
        "p": args.p,
        "block_sizes": block_sizes,
        "active_idx": active_idx.tolist(),
        "active_blocks": active_blocks.tolist(),
        "alpha_active": alpha[active_idx].tolist(),
        "seed": args.seed,
    }
    (table_dir / "task022_data_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    print(f"saved manifest {manifest_path}")


if __name__ == "__main__":
    main()
