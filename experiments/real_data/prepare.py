#!/usr/bin/env python3
from pathlib import Path
import json
import shutil
import numpy as np
import pandas as pd

R = 100
M_LIST = [10, 20, 30, 40, 50]
SEED = 26062450

def safe_sd(x, axis=0, keepdims=False):
    sd = np.std(x, axis=axis, keepdims=keepdims)
    sd = np.asarray(sd)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return sd

def safe_div(a, b):
    return a / np.maximum(np.abs(b), 1e-8)

def as_str_array(x):
    return np.asarray(x).astype(str)

def copy_if_exists(src, dst_dir):
    if src is not None and Path(src).exists():
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / Path(src).name
        if not dst.exists():
            shutil.copy2(src, dst)
        return dst
    return None

def build_concrete53_from_raw8(X_raw8, raw_feature_names, final_feature_names, phys_feature_names):
    """
    Rebuild concrete cleanphys53:
      44 degree-2 polynomial columns from raw 8 variables, no bias
      9 physical/ratio features from raw physical variables
    """
    X_raw8 = np.asarray(X_raw8, dtype=float)
    raw_feature_names = [str(x) for x in raw_feature_names]
    final_feature_names = [str(x) for x in final_feature_names]
    phys_feature_names = [str(x) for x in phys_feature_names]

    expected_raw = [
        "cement",
        "blast_furnace_slag",
        "fly_ash",
        "water",
        "superplasticizer",
        "coarse_aggregate",
        "fine_aggregate",
        "age",
    ]
    if raw_feature_names != expected_raw:
        raise ValueError(f"Unexpected concrete raw feature order: {raw_feature_names}")

    # sklearn PolynomialFeatures(degree=2, include_bias=False) order:
    # raw features, then i<=j products.
    poly_cols = []
    poly_names = []

    p = X_raw8.shape[1]
    for j in range(p):
        poly_cols.append(X_raw8[:, j])
        poly_names.append(raw_feature_names[j])

    for i in range(p):
        for j in range(i, p):
            poly_cols.append(X_raw8[:, i] * X_raw8[:, j])
            if i == j:
                poly_names.append(f"{raw_feature_names[i]}^2")
            else:
                poly_names.append(f"{raw_feature_names[i]} {raw_feature_names[j]}")

    Xpoly = np.column_stack(poly_cols)

    cement = X_raw8[:, 0]
    slag = X_raw8[:, 1]
    fly_ash = X_raw8[:, 2]
    water = X_raw8[:, 3]
    superplasticizer = X_raw8[:, 4]
    coarse = X_raw8[:, 5]
    fine = X_raw8[:, 6]
    age = X_raw8[:, 7]

    cementitious = cement + slag + fly_ash
    total_aggregate = coarse + fine
    total_solid = cement + slag + fly_ash + superplasticizer + coarse + fine

    phys_map = {
        "water_to_cement": safe_div(water, cement),
        "water_to_cementitious": safe_div(water, cementitious),
        "superplasticizer_to_cementitious": safe_div(superplasticizer, cementitious),
        "slag_fraction_cementitious": safe_div(slag, cementitious),
        "flyash_fraction_cementitious": safe_div(fly_ash, cementitious),
        "fine_to_total_aggregate": safe_div(fine, total_aggregate),
        "water_to_total_solid": safe_div(water, total_solid),
        "log1p_age": np.log1p(np.maximum(age, 0.0)),
        "sqrt_age": np.sqrt(np.maximum(age, 0.0)),
    }

    Xphys = np.column_stack([phys_map[name] for name in phys_feature_names])
    names = poly_names + phys_feature_names
    X53 = np.column_stack([Xpoly, Xphys])

    if names != final_feature_names:
        raise ValueError(
            "Concrete reconstructed feature names do not match official final_feature_names.\n"
            f"first mismatch: {next(((i,a,b) for i,(a,b) in enumerate(zip(names, final_feature_names)) if a!=b), None)}"
        )
    if X53.shape[1] != 53:
        raise ValueError(f"Concrete p should be 53, got {X53.shape[1]}")

    return X53.astype(np.float64), np.asarray(names, dtype=object)

def load_ames():
    D = np.load(AMES_SRC, allow_pickle=True)
    Xfull = np.asarray(D["X_all_unstandardized"], dtype=np.float64)
    yfull = np.asarray(D["y_log_unstandardized"], dtype=np.float64)
    feature_names = as_str_array(D["feature_names"])
    numeric_cols = as_str_array(D["numeric_cols"])
    categorical_cols = as_str_array(D["categorical_cols"])

    copy_if_exists(AMES_SRC, OUTRAW / "ames")
    copy_if_exists(RAW_AMES, OUTRAW / "ames")

    return {
        "dataset": "ames",
        "Xfull": Xfull,
        "yfull": yfull,
        "feature_names": feature_names,
        "source_npz": str(AMES_SRC),
        "source_raw": str(RAW_AMES),
        "source_note": "Ames clean one-hot final design. y is log SalePrice. 36 numeric + 43 categorical with drop_first giving p=276.",
        "extra_npz": {
            "numeric_cols": numeric_cols,
            "categorical_cols": categorical_cols,
        },
    }

def load_concrete():
    D = np.load(CONC_SRC, allow_pickle=True)

    Xraw8 = np.asarray(D["X_raw8"], dtype=np.float64)
    raw_feature_names = as_str_array(D["raw_feature_names"])
    final_feature_names = as_str_array(D["feature_names"])
    phys_feature_names = as_str_array(D["phys_feature_names"])

    Xfull, feature_names = build_concrete53_from_raw8(
        Xraw8,
        raw_feature_names,
        final_feature_names,
        phys_feature_names,
    )

    # Recover original y scale from repeat 0 standardized source.
    train_idx0 = np.asarray(D["train_indices"][0], dtype=int)
    test_idx0 = np.asarray(D["test_indices"][0], dtype=int)
    yfull = np.empty(Xraw8.shape[0], dtype=np.float64)

    y_mean0 = float(np.asarray(D["y_mean"])[0])
    y_sd0 = float(np.asarray(D["y_std"])[0])
    yfull[train_idx0] = np.asarray(D["y"][0], dtype=np.float64) * y_sd0 + y_mean0
    yfull[test_idx0] = np.asarray(D["ytest"][0], dtype=np.float64) * y_sd0 + y_mean0

    copy_if_exists(CONC_SRC, OUTRAW / "concrete_cleanphys53")

    return {
        "dataset": "concrete_cleanphys53",
        "Xfull": Xfull,
        "yfull": yfull,
        "feature_names": feature_names,
        "source_npz": str(CONC_SRC),
        "source_raw": str(CONC_SRC),
        "source_note": "Concrete cleanphys53 rebuilt from raw 8 physical features: raw8 polynomial degree 2 plus 9 physical features. y recovered to original strength scale from source standardization.",
        "extra_npz": {
            "X_raw8": Xraw8,
            "raw_feature_names": raw_feature_names,
            "phys_feature_names": phys_feature_names,
        },
    }

def load_bike():
    D = np.load(BIKE_SRC, allow_pickle=True)

    feature_names = as_str_array(D["feature_names"])
    train_idx0 = np.asarray(D["train_idx"][0], dtype=int)
    test_idx0 = np.asarray(D["test_idx"][0], dtype=int)

    n = int(max(train_idx0.max(), test_idx0.max()) + 1)
    p = int(np.asarray(D["X"])[0].shape[1])

    Xfull = np.empty((n, p), dtype=np.float64)
    Xfull[train_idx0] = np.asarray(D["X"][0], dtype=np.float64)
    Xfull[test_idx0] = np.asarray(D["Xtest"][0], dtype=np.float64)

    # Recover the log-count response used before standardization from repeat 0.
    y_mean0 = float(np.asarray(D["y_log_train_mean"])[0])
    y_sd0 = float(np.asarray(D["y_log_train_std"])[0])

    yfull = np.empty(n, dtype=np.float64)
    yfull[train_idx0] = np.asarray(D["y"][0], dtype=np.float64) * y_sd0 + y_mean0
    yfull[test_idx0] = np.asarray(D["ytest"][0], dtype=np.float64) * y_sd0 + y_mean0

    y_orig_full = None
    if "y_orig" in D.files and "ytest_orig" in D.files:
        y_orig_full = np.empty(n, dtype=np.float64)
        y_orig_full[train_idx0] = np.asarray(D["y_orig"][0], dtype=np.float64)
        y_orig_full[test_idx0] = np.asarray(D["ytest_orig"][0], dtype=np.float64)

    copy_if_exists(BIKE_SRC, OUTRAW / "bike_fullX_hourK1prod_poly2")

    return {
        "dataset": "bike_fullX_hourK1prod_poly2",
        "Xfull": Xfull,
        "yfull": yfull,
        "feature_names": feature_names,
        "source_npz": str(BIKE_SRC),
        "source_raw": str(BIKE_SRC),
        "source_note": "Bike final design follows latest manuscript source: repeat0 standardized X/Xtest combined from BikeSharing_fullX_hourK1prod_poly2_R100_260605; y recovered to log-count scale from repeat0 standardization.",
        "extra_npz": {
            "hour_feature_names": as_str_array(D["hour_feature_names"]) if "hour_feature_names" in D.files else np.array([], dtype=str),
            "sparse_feature_names": as_str_array(D["sparse_feature_names"]) if "sparse_feature_names" in D.files else np.array([], dtype=str),
            "y_orig_full": y_orig_full if y_orig_full is not None else np.array([], dtype=np.float64),
        },
    }

def make_fixed_split_indices(n, seed):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)

    n_valid = n // 4
    n_test = n // 4
    n_pool = n - n_valid - n_test

    valid_idx = np.sort(perm[:n_valid])
    test_idx = np.sort(perm[n_valid:n_valid + n_test])
    pool_idx = np.sort(perm[n_valid + n_test:])

    assert len(set(valid_idx) & set(test_idx)) == 0
    assert len(set(valid_idx) & set(pool_idx)) == 0
    assert len(set(test_idx) & set(pool_idx)) == 0
    assert len(valid_idx) + len(test_idx) + len(pool_idx) == n

    return pool_idx, valid_idx, test_idx

def make_nested_pool_orders(pool_idx, seed):
    rng = np.random.default_rng(seed)
    orders = np.empty((R, len(pool_idx)), dtype=np.int64)
    nested50 = np.empty((R, 50), dtype=np.int64)

    for r in range(R):
        # Independent random nested order inside the fixed training pool.
        order = pool_idx[rng.permutation(len(pool_idx))]
        orders[r] = order
        nested50[r] = order[:50]

        assert set(nested50[r, :10]).issubset(set(nested50[r, :20]))
        assert set(nested50[r, :20]).issubset(set(nested50[r, :30]))
        assert set(nested50[r, :30]).issubset(set(nested50[r, :40]))
        assert set(nested50[r, :40]).issubset(set(nested50[r, :50]))

    return orders, nested50

def write_split_tables(dataset, pool_idx, valid_idx, test_idx, orders, nested50):
    split_dir = OUTTAB / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame({
        "sample_index": np.concatenate([pool_idx, valid_idx, test_idx]),
        "split": (
            ["train_pool"] * len(pool_idx)
            + ["valid"] * len(valid_idx)
            + ["test"] * len(test_idx)
        ),
    }).to_csv(split_dir / f"{dataset}_fixed_global_50_25_25_split_indices.csv", index=False)

    pd.DataFrame(orders).to_csv(split_dir / f"{dataset}_repeat_train_pool_orders_R100.csv", index=False)
    pd.DataFrame(nested50).to_csv(split_dir / f"{dataset}_nested50_indices_R100.csv", index=False)

def make_dataset_npzs(obj, dataset_seed_offset):
    dataset = obj["dataset"]
    Xfull = np.asarray(obj["Xfull"], dtype=np.float64)
    yfull = np.asarray(obj["yfull"], dtype=np.float64)
    feature_names = as_str_array(obj["feature_names"])

    n, p = Xfull.shape
    if yfull.shape[0] != n:
        raise ValueError(f"{dataset}: y length {yfull.shape[0]} does not match X n {n}")
    if len(feature_names) != p:
        raise ValueError(f"{dataset}: feature_names length {len(feature_names)} does not match p {p}")

    outdir = OUTDATA / dataset
    outdir.mkdir(parents=True, exist_ok=True)

    # Dataset-specific deterministic fixed 50/25/25 split.
    split_seed = SEED + dataset_seed_offset
    nested_seed = SEED + dataset_seed_offset + 100000

    pool_idx, valid_idx, test_idx = make_fixed_split_indices(n, split_seed)
    orders, nested50 = make_nested_pool_orders(pool_idx, nested_seed)

    write_split_tables(dataset, pool_idx, valid_idx, test_idx, orders, nested50)

    n_pool = len(pool_idx)
    n_valid = len(valid_idx)
    n_test = len(test_idx)

    print("\n" + "=" * 120)
    print("DATASET:", dataset)
    print("n, p:", n, p)
    print("fixed split sizes: pool", n_pool, "valid", n_valid, "test", n_test)
    print("split_seed:", split_seed, "nested_seed:", nested_seed)
    print("source:", obj["source_npz"])
    print("note:", obj["source_note"])

    feature_table = pd.DataFrame({
        "dataset": dataset,
        "feature_index_0based": np.arange(p),
        "feature_index_1based": np.arange(1, p + 1),
        "feature_name": feature_names,
    })
    feature_table.to_csv(OUTTAB / f"{dataset}_feature_names_used_in_final_fixedsplit.csv", index=False)

    saved_paths = []

    for M in M_LIST:
        X = np.empty((R, M, p), dtype=np.float32)
        y = np.empty((R, M), dtype=np.float32)

        Xvalid = np.empty((R, n_valid, p), dtype=np.float32)
        yvalid = np.empty((R, n_valid), dtype=np.float32)

        Xtest = np.empty((R, n_test, p), dtype=np.float32)
        ytest = np.empty((R, n_test), dtype=np.float32)

        train_idx_all = np.empty((R, M), dtype=np.int64)
        pool_idx_all = np.tile(pool_idx[None, :], (R, 1)).astype(np.int64)
        valid_idx_all = np.tile(valid_idx[None, :], (R, 1)).astype(np.int64)
        test_idx_all = np.tile(test_idx[None, :], (R, 1)).astype(np.int64)

        X_mean_train = np.empty((R, p), dtype=np.float32)
        X_sd_train = np.empty((R, p), dtype=np.float32)
        y_mean_train = np.empty(R, dtype=np.float32)
        y_sd_train = np.empty(R, dtype=np.float32)

        for r in range(R):
            train_idx = orders[r, :M]
            train_idx_all[r] = train_idx

            Xtr_raw = Xfull[train_idx]
            ytr_raw = yfull[train_idx]

            mu = Xtr_raw.mean(axis=0)
            sd = safe_sd(Xtr_raw, axis=0)
            ymu = float(ytr_raw.mean())
            ysd = float(safe_sd(ytr_raw, axis=0))

            X[r] = ((Xtr_raw - mu) / sd).astype(np.float32)
            y[r] = ((ytr_raw - ymu) / ysd).astype(np.float32)

            Xvalid[r] = ((Xfull[valid_idx] - mu) / sd).astype(np.float32)
            yvalid[r] = ((yfull[valid_idx] - ymu) / ysd).astype(np.float32)

            Xtest[r] = ((Xfull[test_idx] - mu) / sd).astype(np.float32)
            ytest[r] = ((yfull[test_idx] - ymu) / ysd).astype(np.float32)

            X_mean_train[r] = mu.astype(np.float32)
            X_sd_train[r] = sd.astype(np.float32)
            y_mean_train[r] = ymu
            y_sd_train[r] = ysd

        # Sanity checks: valid/test identical across repeats at index level.
        assert np.all(valid_idx_all == valid_idx_all[0])
        assert np.all(test_idx_all == test_idx_all[0])
        assert np.all(pool_idx_all == pool_idx_all[0])

        out = outdir / f"{dataset}_M{M}_R100_fixedValidTest50_25_25_nestedM_seed{SEED}.npz"

        save_dict = dict(
            dataset=np.array(dataset),
            split_protocol=np.array(
                "final_upload_fixed_global_50_25_25_valid_test; nested M10-M50 inside fixed training pool"
            ),
            M=np.array(M, dtype=np.int64),
            R=np.array(R, dtype=np.int64),
            seed=np.array(SEED, dtype=np.int64),
            split_seed=np.array(split_seed, dtype=np.int64),
            nested_seed=np.array(nested_seed, dtype=np.int64),

            X=X,
            y=y,
            Xvalid=Xvalid,
            yvalid=yvalid,
            Xtest=Xtest,
            ytest=ytest,

            Xraw=Xfull.astype(np.float32),
            yraw=yfull.astype(np.float32),

            global_train_pool_indices=pool_idx.astype(np.int64),
            global_valid_indices=valid_idx.astype(np.int64),
            global_test_indices=test_idx.astype(np.int64),

            train_pool_order_indices=orders.astype(np.int64),
            nested50_train_idx=nested50.astype(np.int64),

            train_idx=train_idx_all,
            train_indices=train_idx_all,
            pool_idx=pool_idx_all,
            fit_pool_indices=pool_idx_all,
            valid_idx=valid_idx_all,
            test_idx=test_idx_all,
            valid_indices=valid_idx_all,
            test_indices=test_idx_all,

            X_mean_train=X_mean_train,
            X_sd_train=X_sd_train,
            y_mean_train=y_mean_train,
            y_sd_train=y_sd_train,

            feature_names=feature_names.astype(object),
            n_full=np.array(n, dtype=np.int64),
            p_dim=np.array(p, dtype=np.int64),
            n_pool=np.array(n_pool, dtype=np.int64),
            n_valid=np.array(n_valid, dtype=np.int64),
            n_test=np.array(n_test, dtype=np.int64),
            source_npz=np.array(obj["source_npz"]),
            source_raw=np.array(obj["source_raw"]),
            source_note=np.array(obj["source_note"]),
        )

        for k, v in obj.get("extra_npz", {}).items():
            if v is not None:
                save_dict[k] = v

        np.savez_compressed(out, **save_dict)
        saved_paths.append(out)

        print("saved:", out)
        print("  X", X.shape, "Xvalid", Xvalid.shape, "Xtest", Xtest.shape)
        print("  valid/test fixed across repeats:", bool(np.all(valid_idx_all == valid_idx_all[0]) and np.all(test_idx_all == test_idx_all[0])))

    return {
        "dataset": dataset,
        "n": n,
        "p": p,
        "n_pool": n_pool,
        "n_valid": n_valid,
        "n_test": n_test,
        "split_seed": split_seed,
        "nested_seed": nested_seed,
        "source_npz": obj["source_npz"],
        "saved_npz": [str(x) for x in saved_paths],
    }

def main():
    global AMES_SRC, CONC_SRC, BIKE_SRC, RAW_AMES, OUTDATA, OUTTAB, OUTMETA, OUTRAW
    import argparse
    parser = argparse.ArgumentParser(description="Rebuild nested splits from the recorded processed sources; these source datasets are not bundled.")
    for name in ['ames-source', 'concrete-source', 'bike-source']:
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--ames-raw', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    AMES_SRC, CONC_SRC, BIKE_SRC, RAW_AMES = args.ames_source, args.concrete_source, args.bike_source, args.ames_raw
    for source in [AMES_SRC, CONC_SRC, BIKE_SRC]:
        if not source.is_file(): parser.error(f'Missing source: {source}')
    base = args.output.resolve()
    base.mkdir(parents=True, exist_ok=False)
    OUTDATA, OUTTAB, OUTMETA, OUTRAW = (base / x for x in ['data_inputs', 'tables', 'metadata', 'raw_data'])
    for directory in [OUTDATA, OUTTAB, OUTMETA, OUTRAW]: directory.mkdir()

    loaders = [
        (load_ames, 1000),
        (load_concrete, 2000),
        (load_bike, 3000),
    ]

    summaries = []
    for loader, offset in loaders:
        obj = loader()
        summaries.append(make_dataset_npzs(obj, offset))

    summary_rows = []
    for s in summaries:
        for p in s["saved_npz"]:
            row = {k: v for k, v in s.items() if k != "saved_npz"}
            row["npz"] = p
            summary_rows.append(row)

    summary = pd.DataFrame(summary_rows)
    summary_out = OUTTAB / "step01_final_fixedsplit_nestedM_npz_summary.csv"
    summary.to_csv(summary_out, index=False)

    meta = {
        "R": R,
        "M_LIST": M_LIST,
        "SEED": SEED,
        "split_rule": "n_valid=floor(n/4), n_test=floor(n/4), n_pool=n-n_valid-n_test",
        "valid_test_fixed_across_repeats": True,
        "training_pool_fixed_across_repeats": True,
        "training_subsets_nested_within_repeat": True,
        "summary_csv": str(summary_out),
    }
    meta_out = OUTMETA / "step01_final_fixedsplit_nestedM_data_manifest.json"
    with open(meta_out, "w") as f:
        json.dump(meta, f, indent=2)

    print("\n" + "=" * 120)
    print("DONE Step 01")
    print("summary:", summary_out)
    print("manifest:", meta_out)
    print("=" * 120)

if __name__ == "__main__":
    main()
