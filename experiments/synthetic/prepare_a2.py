#!/usr/bin/env python3
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

M_GRID = [10, 20, 30, 40, 50]
NEW_NOISE_SD = 0.45
SEED = 26061645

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
    X = X - X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, ddof=1, keepdims=True)
    sd[sd < 1e-12] = 1.0
    Z = X / sd
    C = (Z.T @ Z) / (X.shape[0] - 1)

    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(C, vmin=-1, vmax=1, cmap="coolwarm", interpolation="nearest")
    ax.set_title("A2 synthetic: repeat 0 full-pool input correlation")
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
    import argparse
    parser = argparse.ArgumentParser(description="Generate A2 from the A1 master, preserving X and split indices.")
    parser.add_argument('--a1-master', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    A1_MASTER = args.a1_master.resolve()
    A2ROOT = args.output.resolve()
    A2ROOT.mkdir(parents=True, exist_ok=False)
    DATA_DIR, FIGDIR, TABDIR = (A2ROOT / x for x in ['data_inputs', 'figures', 'tables'])
    for directory in [DATA_DIR, FIGDIR, TABDIR]: directory.mkdir()

    D = np.load(A1_MASTER, allow_pickle=True)

    X_all = D["X_all"].astype(np.float32)
    signal_all = D["signal_all"].astype(np.float32)

    R, n_total, p = X_all.shape

    beta = D["beta"].astype(np.float32)
    active_idx = D["active_idx"]
    active_blocks = D["active_blocks"]
    inactive_block = D["inactive_block"]
    block_sizes = D["block_sizes"].astype(np.int64)
    block_id = D["block_id"].astype(np.int64)
    rho_by_block = D["rho_by_block"].astype(np.float32)

    train_pool_indices = D["train_pool_indices"].astype(np.int64)
    valid_indices = D["valid_indices"].astype(np.int64)
    test_indices = D["test_indices"].astype(np.int64)
    perm_all = D["perm_all"].astype(np.int64)

    n_train_pool = int(D["n_train_pool"])
    n_valid = int(D["n_valid"])
    n_test = int(D["n_test"])

    print("Making A2 from A1 master")
    print("A1_MASTER:", A1_MASTER)
    print("R, n_total, p:", R, n_total, p)
    print("same X: yes")
    print("same split indices: yes")
    print("new y_noise:", NEW_NOISE_SD)
    print("beta active:", beta[active_idx[0]])
    print("active idx:", active_idx[0])
    print("block sizes:", block_sizes)

    noise_all = np.empty_like(signal_all, dtype=np.float32)
    y_all = np.empty_like(signal_all, dtype=np.float32)

    for r in range(R):
        rng = np.random.default_rng(SEED + 1000 * r)
        noise = rng.normal(scale=NEW_NOISE_SD, size=n_total).astype(np.float32)
        y = signal_all[r] + noise
        noise_all[r] = noise
        y_all[r] = y

        if r < 3:
            print(
                f"repeat {r}: signal_sd={signal_all[r].std(ddof=1):.4g}, "
                f"noise_sd={noise.std(ddof=1):.4g}, "
                f"SNR={np.var(signal_all[r], ddof=1)/np.var(noise, ddof=1):.4g}"
            )

    master_path = DATA_DIR / "syntheticA2_SAMEXSPLIT_UNEQUALbeta_noise0p45_R100_total1000_pool500_250_250_p600_K4_MASTER_260616.npz"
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
        beta=beta,
        active_idx=active_idx,
        active_blocks=active_blocks,
        inactive_block=inactive_block,
        block_sizes=block_sizes,
        block_id=block_id,
        rho_by_block=rho_by_block,
        rho_between=D["rho_between"],
        rho_within_low=D["rho_within_low"],
        rho_within_high=D["rho_within_high"],
        y_noise=np.float32(NEW_NOISE_SD),
        feature_names=D["feature_names"],
        R=R,
        n_total=n_total,
        n_train_pool=n_train_pool,
        n_valid=n_valid,
        n_test=n_test,
        seed=SEED,
        parent_A1_master=str(A1_MASTER),
        split_design="A2 uses same X pools and same train-pool/valid/test split indices as A1; only y-noise is regenerated with sd=0.45.",
    )
    print("saved master:", master_path)

    manifest_rows = []

    for M in M_GRID:
        Xtr_list, ytr_list = [], []
        Xva_list, yva_list = [], []
        Xte_list, yte_list = [], []
        tr_idx_list, va_idx_list, te_idx_list = [], [], []
        xmu_list, xsd_list, ymu_list, ysd_list = [], [], [], []

        for r in range(R):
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
            tr_idx_list.append(tr)
            va_idx_list.append(va)
            te_idx_list.append(te)
            xmu_list.append(xmu)
            xsd_list.append(xsd)
            ymu_list.append(ymu)
            ysd_list.append(ysd)

        out_path = DATA_DIR / f"syntheticA2_SAMEXSPLIT_UNEQUALbeta_noise0p45_R100_total1000_trainpool500_valid250_test250_M{M}_p600_K4_260616.npz"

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

            beta=beta,
            active_idx=active_idx,
            active_blocks=active_blocks,
            inactive_block=inactive_block,
            block_sizes=block_sizes,
            block_id=block_id,
            rho_by_block=rho_by_block,
            rho_between=D["rho_between"],
            y_noise=np.float32(NEW_NOISE_SD),
            feature_names=D["feature_names"],

            R=R,
            M=M,
            n_train=M,
            n_train_pool=n_train_pool,
            n_valid=n_valid,
            n_test=n_test,
            n_total=n_total,
            p=p,
            K_true=active_idx.shape[1],
            seed=SEED,
            preprocessing="For each M and repeat, X and y are standardized using only the selected M training samples; validation/test use the same train statistics.",
            master_pool_file=str(master_path),
            parent_A1_master=str(A1_MASTER),
            split_design="A2 uses same X pools and same train-pool/valid/test split indices as A1; only y-noise is regenerated with sd=0.45.",
        )

        print("saved:", out_path)
        print("  X:", np.stack(Xtr_list).shape, "Xvalid:", np.stack(Xva_list).shape, "Xtest:", np.stack(Xte_list).shape)

        manifest_rows.append({
            "M": M,
            "n_train": M,
            "n_train_pool": n_train_pool,
            "n_valid": n_valid,
            "n_test": n_test,
            "n_total": n_total,
            "y_noise": NEW_NOISE_SD,
            "npz": str(out_path),
        })

    manifest = pd.DataFrame(manifest_rows)
    manifest.to_csv(TABDIR / "A2_Mgrid_R100_total1000_trainpool500_valid250_test250_manifest.csv", index=False)
    print("saved manifest:", TABDIR / "A2_Mgrid_R100_total1000_trainpool500_valid250_test250_manifest.csv")

    meta = {
        "dataset": "A2",
        "parent": str(A1_MASTER),
        "same_X_as_A1": True,
        "same_splits_as_A1": True,
        "R": R,
        "n_total": n_total,
        "n_train_pool": n_train_pool,
        "n_valid": n_valid,
        "n_test": n_test,
        "M_grid": ",".join(map(str, M_GRID)),
        "p": p,
        "block_sizes": ",".join(map(str, block_sizes.tolist())),
        "active_idx": ",".join(map(str, active_idx[0].tolist())),
        "beta_active": ",".join(map(str, beta[active_idx[0]].tolist())),
        "rho_between": float(D["rho_between"]),
        "rho_within_low": float(D["rho_within_low"]),
        "rho_within_high": float(D["rho_within_high"]),
        "y_noise": NEW_NOISE_SD,
        "seed": SEED,
    }
    pd.Series(meta).to_csv(TABDIR / "A2_Mgrid_R100_total1000_metadata.csv")
    print("saved metadata:", TABDIR / "A2_Mgrid_R100_total1000_metadata.csv")

    out_png = FIGDIR / "syntheticA2_repeat000_full1000_corr_heatmap_260616.png"
    plot_corr_heatmap(X_all[0], block_sizes, active_idx[0], out_png)
    print("saved heatmap:", out_png)

if __name__ == "__main__":
    main()
