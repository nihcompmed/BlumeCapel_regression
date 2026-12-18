#!/usr/bin/env python3
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def parse_int_list(s):
    return [int(x.strip()) for x in str(s).split(",") if x.strip()]

def parse_float_list(s):
    return [float(x.strip()) for x in str(s).split(",") if x.strip()]

def make_block_ids(block_sizes):
    block_id = []
    for b, s in enumerate(block_sizes):
        block_id.extend([b] * s)
    return np.asarray(block_id, dtype=np.int64)

def make_X_block_factor(rng, n, block_sizes, rho_by_block, rho_between):
    p = int(sum(block_sizes))
    X = np.empty((n, p), dtype=np.float64)

    g = rng.normal(size=(n, 1))
    start = 0
    for b, s in enumerate(block_sizes):
        rho = float(rho_by_block[b])
        if rho <= rho_between:
            raise ValueError(f"rho_within={rho} must be > rho_between={rho_between}")

        z = rng.normal(size=(n, 1))
        e = rng.normal(size=(n, s))

        X[:, start:start+s] = (
            np.sqrt(rho_between) * g
            + np.sqrt(rho - rho_between) * z
            + np.sqrt(1.0 - rho) * e
        )
        start += s

    X -= X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, ddof=0, keepdims=True)
    sd[sd < 1e-12] = 1.0
    X /= sd
    return X.astype(np.float32)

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

def plot_corr_heatmap(X, block_sizes, active_idx, out_png):
    C = np.corrcoef(X, rowvar=False)
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(C, vmin=-1, vmax=1, cmap="coolwarm", interpolation="nearest")
    ax.set_title("A1b synthetic: repeat 0 full-pool input correlation")
    ax.set_xlabel("feature")
    ax.set_ylabel("feature")

    boundaries = np.cumsum(block_sizes)
    for bd in boundaries[:-1]:
        ax.axhline(bd - 0.5, color="black", lw=0.6)
        ax.axvline(bd - 0.5, color="black", lw=0.6)

    for j in active_idx:
        ax.plot(j, j, marker="o", color="black", markersize=4)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Pearson correlation")
    fig.tight_layout()
    fig.savefig(out_png, dpi=250)
    plt.close(fig)

def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--outdir", required=True)
    ap.add_argument("--R", type=int, default=100)
    ap.add_argument("--n-total", type=int, default=1000)
    ap.add_argument("--n-train-pool", type=int, default=500)
    ap.add_argument("--n-valid", type=int, default=250)
    ap.add_argument("--n-test", type=int, default=250)
    ap.add_argument("--M-grid", type=str, default="10,20,30,40,50")

    ap.add_argument("--p", type=int, default=600)
    ap.add_argument("--block-sizes", type=str, default="99,108,120,133,140")
    ap.add_argument("--active-idx", type=str, default="39,158,267,406")
    ap.add_argument("--fixed-beta-active", type=str, default="1,-1,1,-1")
    ap.add_argument("--beta-scale", type=float, default=1.2)
    ap.add_argument("--use-beta-active-directly", action="store_true",
                    help="Use --fixed-beta-active values directly instead of normalizing them to beta-scale.")

    ap.add_argument("--rho-within-low", type=float, default=0.88)
    ap.add_argument("--rho-within-high", type=float, default=0.97)
    ap.add_argument("--rho-between", type=float, default=0.05)
    ap.add_argument("--y-noise", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=26061601)
    ap.add_argument("--make-heatmap", action="store_true")

    args = ap.parse_args()

    if args.n_train_pool + args.n_valid + args.n_test != args.n_total:
        raise ValueError(
            f"Need n_train_pool + n_valid + n_test = n_total, got "
            f"{args.n_train_pool}+{args.n_valid}+{args.n_test}!={args.n_total}"
        )

    outdir = Path(args.outdir)
    data_dir = outdir / "data_inputs"
    fig_dir = outdir / "figures"
    tab_dir = outdir / "tables"
    data_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    M_grid = parse_int_list(args.M_grid)
    block_sizes = parse_int_list(args.block_sizes)
    active_idx = np.asarray(parse_int_list(args.active_idx), dtype=np.int64)
    fixed_beta_active = np.asarray(parse_float_list(args.fixed_beta_active), dtype=np.float64)

    if max(M_grid) > args.n_train_pool:
        raise ValueError(f"max(M_grid)={max(M_grid)} > n_train_pool={args.n_train_pool}")

    assert sum(block_sizes) == args.p
    assert len(active_idx) == len(fixed_beta_active)

    p = args.p
    block_id = make_block_ids(block_sizes)

    block_ends = np.cumsum(block_sizes)
    block_starts = np.r_[0, block_ends[:-1]]
    active_blocks = []
    for j in active_idx:
        b = int(np.where((j >= block_starts) & (j < block_ends))[0][0])
        active_blocks.append(b)
    active_blocks = np.asarray(active_blocks, dtype=np.int64)

    beta = np.zeros(p, dtype=np.float64)
    if args.use_beta_active_directly:
        beta_active = fixed_beta_active.astype(np.float64)
    else:
        beta_active = fixed_beta_active / np.sqrt(np.sum(fixed_beta_active ** 2)) * args.beta_scale
    beta[active_idx] = beta_active

    feature_names = np.asarray([f"x{j:03d}" for j in range(p)], dtype=object)

    print("A1b corrected M-grid design")
    print("R:", args.R)
    print("n_total:", args.n_total)
    print("split:", args.n_train_pool, args.n_valid, args.n_test)
    print("M_grid:", M_grid)
    print("p:", p)
    print("block_sizes:", block_sizes)
    print("active_idx:", active_idx.tolist())
    print("active_blocks:", active_blocks.tolist())
    print("beta_active:", beta[active_idx])
    print("rho_between:", args.rho_between)
    print("rho_within:", args.rho_within_low, args.rho_within_high)
    print("y_noise:", args.y_noise)

    X_all = np.empty((args.R, args.n_total, p), dtype=np.float32)
    y_all = np.empty((args.R, args.n_total), dtype=np.float32)
    signal_all = np.empty((args.R, args.n_total), dtype=np.float32)
    noise_all = np.empty((args.R, args.n_total), dtype=np.float32)
    rho_by_block_all = np.empty((args.R, len(block_sizes)), dtype=np.float32)

    train_pool_indices = np.empty((args.R, args.n_train_pool), dtype=np.int64)
    valid_indices = np.empty((args.R, args.n_valid), dtype=np.int64)
    test_indices = np.empty((args.R, args.n_test), dtype=np.int64)
    perm_all = np.empty((args.R, args.n_total), dtype=np.int64)

    for r in range(args.R):
        rrng = np.random.default_rng(args.seed + 1000 * r)

        rho_by_block = rrng.uniform(args.rho_within_low, args.rho_within_high, size=len(block_sizes))
        X = make_X_block_factor(
            rrng,
            n=args.n_total,
            block_sizes=block_sizes,
            rho_by_block=rho_by_block,
            rho_between=args.rho_between,
        )

        signal = X @ beta
        noise = rrng.normal(scale=args.y_noise, size=args.n_total)
        y = signal + noise

        perm = rrng.permutation(args.n_total)
        tr_pool = perm[:args.n_train_pool]
        va = perm[args.n_train_pool:args.n_train_pool + args.n_valid]
        te = perm[args.n_train_pool + args.n_valid:]

        X_all[r] = X
        y_all[r] = y.astype(np.float32)
        signal_all[r] = signal.astype(np.float32)
        noise_all[r] = noise.astype(np.float32)
        rho_by_block_all[r] = rho_by_block.astype(np.float32)
        perm_all[r] = perm.astype(np.int64)

        train_pool_indices[r] = tr_pool
        valid_indices[r] = va
        test_indices[r] = te

        if r < 3:
            print(
                f"repeat {r}: train_pool={len(tr_pool)}, valid={len(va)}, test={len(te)}, "
                f"rho={np.round(rho_by_block, 4)}, signal_sd={signal.std():.4g}, y_sd={y.std():.4g}"
            )

    master_path = data_dir / "syntheticA1b_FIXEDSUPPORT_FIXEDBETA_STRONGwithin_R100_total1000_pool500_250_250_p600_K4_MASTER_260616.npz"
    np.savez_compressed(
        master_path,
        X_all=X_all,
        y_all=y_all,
        signal_all=signal_all,
        noise_all=noise_all,
        perm_all=perm_all,
        train_pool_indices=train_pool_indices,
        valid_indices=valid_indices,
        test_indices=test_indices,
        beta=beta.astype(np.float32),
        active_idx=np.tile(active_idx[None, :], (args.R, 1)),
        active_blocks=np.tile(active_blocks[None, :], (args.R, 1)),
        inactive_block=np.asarray([4] * args.R, dtype=np.int64),
        block_sizes=np.asarray(block_sizes, dtype=np.int64),
        block_id=block_id,
        rho_by_block=rho_by_block_all,
        rho_between=np.float32(args.rho_between),
        rho_within_low=np.float32(args.rho_within_low),
        rho_within_high=np.float32(args.rho_within_high),
        y_noise=np.float32(args.y_noise),
        feature_names=feature_names,
        R=args.R,
        n_total=args.n_total,
        n_train_pool=args.n_train_pool,
        n_valid=args.n_valid,
        n_test=args.n_test,
        seed=args.seed,
        split_design="For each repeat: 1000 total -> 500 train-pool + 250 validation + 250 test. M-grid is nested inside the 500 train-pool.",
    )
    print("saved master:", master_path)

    manifest_rows = []

    for M in M_grid:
        Xtr_list, ytr_list = [], []
        Xva_list, yva_list = [], []
        Xte_list, yte_list = [], []
        tr_idx_list, va_idx_list, te_idx_list = [], [], []
        xmu_list, xsd_list, ymu_list, ysd_list = [], [], [], []

        for r in range(args.R):
            tr = train_pool_indices[r, :M]
            va = valid_indices[r]
            te = test_indices[r]

            Xtr0 = X_all[r, tr]
            Xva0 = X_all[r, va]
            Xte0 = X_all[r, te]

            ytr0 = y_all[r, tr]
            yva0 = y_all[r, va]
            yte0 = y_all[r, te]

            Xtr, Xva, Xte, xmu, xsd = standardize_train_apply(Xtr0, Xva0, Xte0)
            ytr, yva, yte, ymu, ysd = standardize_y_train_apply(ytr0, yva0, yte0)

            Xtr_list.append(Xtr)
            Xva_list.append(Xva)
            Xte_list.append(Xte)
            ytr_list.append(ytr)
            yva_list.append(yva)
            yte_list.append(yte)

            tr_idx_list.append(tr.astype(np.int64))
            va_idx_list.append(va.astype(np.int64))
            te_idx_list.append(te.astype(np.int64))
            xmu_list.append(xmu)
            xsd_list.append(xsd)
            ymu_list.append(ymu)
            ysd_list.append(ysd)

        out_path = data_dir / f"syntheticA1b_FIXEDSUPPORT_FIXEDBETA_STRONGwithin_R100_total1000_trainpool500_valid250_test250_M{M}_p600_K4_260616.npz"

        np.savez_compressed(
            out_path,
            X=np.stack(Xtr_list).astype(np.float32),
            y=np.stack(ytr_list).astype(np.float32),
            Xvalid=np.stack(Xva_list).astype(np.float32),
            yvalid=np.stack(yva_list).astype(np.float32),
            Xtest=np.stack(Xte_list).astype(np.float32),
            ytest=np.stack(yte_list).astype(np.float32),

            X_train=np.stack(Xtr_list).astype(np.float32),
            y_train=np.stack(ytr_list).astype(np.float32),
            X_val=np.stack(Xva_list).astype(np.float32),
            y_val=np.stack(yva_list).astype(np.float32),
            X_test=np.stack(Xte_list).astype(np.float32),
            y_test=np.stack(yte_list).astype(np.float32),

            train_indices=np.stack(tr_idx_list),
            valid_indices=np.stack(va_idx_list),
            test_indices=np.stack(te_idx_list),
            train_pool_indices=train_pool_indices,

            X_mean_train=np.stack(xmu_list).astype(np.float32),
            X_sd_train=np.stack(xsd_list).astype(np.float32),
            y_mean_train=np.asarray(ymu_list, dtype=np.float32),
            y_sd_train=np.asarray(ysd_list, dtype=np.float32),

            beta=beta.astype(np.float32),
            active_idx=np.tile(active_idx[None, :], (args.R, 1)),
            active_blocks=np.tile(active_blocks[None, :], (args.R, 1)),
            inactive_block=np.asarray([4] * args.R, dtype=np.int64),
            block_sizes=np.asarray(block_sizes, dtype=np.int64),
            block_id=block_id,
            rho_by_block=rho_by_block_all,
            rho_between=np.float32(args.rho_between),
            y_noise=np.float32(args.y_noise),
            feature_names=feature_names,

            R=args.R,
            M=M,
            n_train=M,
            n_train_pool=args.n_train_pool,
            n_valid=args.n_valid,
            n_test=args.n_test,
            n_total=args.n_total,
            p=p,
            K_true=len(active_idx),
            seed=args.seed,
            preprocessing="For each M and repeat, X and y are standardized using only the selected M training samples; validation/test use the same train statistics.",
            master_pool_file=str(master_path),
            split_design="For each repeat: 1000 total -> 500 train-pool + 250 validation + 250 test. M-grid is nested inside the 500 train-pool.",
        )

        print("saved:", out_path)
        print("  X:", np.stack(Xtr_list).shape, "Xvalid:", np.stack(Xva_list).shape, "Xtest:", np.stack(Xte_list).shape)

        manifest_rows.append({
            "M": M,
            "n_train": M,
            "n_train_pool": args.n_train_pool,
            "n_valid": args.n_valid,
            "n_test": args.n_test,
            "n_total": args.n_total,
            "npz": str(out_path),
        })

    manifest = pd.DataFrame(manifest_rows)
    manifest.to_csv(tab_dir / "A1b_Mgrid_R100_total1000_trainpool500_valid250_test250_manifest.csv", index=False)
    print("saved manifest:", tab_dir / "A1b_Mgrid_R100_total1000_trainpool500_valid250_test250_manifest.csv")

    if args.make_heatmap:
        out_png = fig_dir / "syntheticA1b_repeat000_full1000_corr_heatmap_260616.png"
        plot_corr_heatmap(X_all[0], block_sizes, active_idx, out_png)
        print("saved heatmap:", out_png)

    meta = {
        "R": args.R,
        "n_total": args.n_total,
        "n_train_pool": args.n_train_pool,
        "n_valid": args.n_valid,
        "n_test": args.n_test,
        "M_grid": ",".join(map(str, M_grid)),
        "p": p,
        "block_sizes": ",".join(map(str, block_sizes)),
        "active_idx": ",".join(map(str, active_idx.tolist())),
        "active_blocks": ",".join(map(str, active_blocks.tolist())),
        "beta_active": ",".join(map(str, beta[active_idx].tolist())),
        "rho_within_low": args.rho_within_low,
        "rho_within_high": args.rho_within_high,
        "rho_between": args.rho_between,
        "y_noise": args.y_noise,
        "seed": args.seed,
        "split_design": "1000 total -> 500 train-pool + 250 validation + 250 test; M-grid nested inside train-pool",
    }
    pd.Series(meta).to_csv(tab_dir / "A1b_Mgrid_R100_total1000_metadata.csv")
    print("saved metadata:", tab_dir / "A1b_Mgrid_R100_total1000_metadata.csv")

if __name__ == "__main__":
    main()
