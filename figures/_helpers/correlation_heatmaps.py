#!/usr/bin/env python3
from pathlib import Path
import os
import glob
import re
import shutil
from datetime import datetime

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path("/data/duanx3/vg2bc_upload")
FIG1ROOT = ROOT / "results/fig1_input_correlation_heatmaps_6panels_260621"
OUTFIG = FIG1ROOT / "figures"
OUTTAB = FIG1ROOT / "tables"
OUTFIG.mkdir(parents=True, exist_ok=True)
OUTTAB.mkdir(parents=True, exist_ok=True)

FINAL_FIG_DIR = ROOT / "figures"
FINAL_FIG_DIR.mkdir(parents=True, exist_ok=True)

OLD_CORR5 = ROOT / "results/input_correlation_heatmaps_all5_260616"

PANELS = [
    ("A1/A2", "Synthetic A1/A2 blocks"),
    ("gasoline", "Gasoline"),
    ("riboflavin", "Riboflavin"),
    ("ames", "Ames housing"),
    ("concrete", "Concrete"),
    ("bike", "Bike sharing"),
]

USE_ABS_CORR = False
RIBO_CLUSTER_ORDER = True


def find_first_existing(paths):
    for p in paths:
        p = Path(p)
        if p.exists():
            return p
    return None


def glob_first(patterns):
    hits = []
    for pat in patterns:
        hits.extend(glob.glob(str(pat)))
    hits = sorted(set(hits))
    return Path(hits[0]) if hits else None


def read_corr_csv(path):
    path = Path(path)
    df = pd.read_csv(path, index_col=0)
    C = df.to_numpy(dtype=float)
    names = df.columns.astype(str).tolist()
    return C, names


def clean_X(X):
    X = np.asarray(X, dtype=np.float64)
    good = np.all(np.isfinite(X), axis=0)
    sd = np.nanstd(X[:, good], axis=0)
    good_sub = sd > 1e-12
    kept = np.where(good)[0][good_sub]
    return X[:, kept], kept


def corr_from_X(X):
    Xc, kept = clean_X(X)
    Xc = Xc - Xc.mean(axis=0, keepdims=True)
    sd = Xc.std(axis=0, ddof=1, keepdims=True)
    sd[sd == 0] = 1.0
    Z = Xc / sd
    C = (Z.T @ Z) / max(1, Z.shape[0] - 1)
    C = np.clip(C, -1.0, 1.0)
    return C, kept


def to_2d(X):
    X = np.asarray(X)
    if X.ndim == 2:
        return X
    if X.ndim == 3:
        return X[0]
    raise ValueError(f"Cannot convert shape {X.shape} to 2D.")


def as_str_list(x):
    try:
        return np.asarray(x).astype(str).reshape(-1).tolist()
    except Exception:
        return []


def extract_X_from_npz(npz_path):
    D = np.load(npz_path, allow_pickle=True)

    preferred = [
        "Xraw", "X_raw", "X_all_unstandardized", "X_all_raw",
        "Xfull", "X_full", "X_all", "X"
    ]

    X = None
    key_used = None

    for k in preferred:
        if k in D.files:
            arr = np.asarray(D[k])
            if arr.ndim in (2, 3):
                X = to_2d(arr)
                key_used = k
                break

    # If repeated split arrays exist, reconstruct repeat 0 full split.
    if "X" in D.files and np.asarray(D["X"]).ndim == 3:
        chunks = []
        used = []
        for k in ["X", "X_valid", "Xvalid", "X_val", "Xval", "X_test", "Xtest"]:
            if k in D.files:
                arr = np.asarray(D[k])
                chunks.append(arr[0] if arr.ndim == 3 else arr)
                used.append(k)
        if len(chunks) >= 2:
            X = np.vstack(chunks)
            key_used = "repeat0_concat_" + "_".join(used)

    if X is None:
        raise KeyError(f"No usable X key found in {npz_path}. Keys={D.files}")

    names = None
    for k in ["feature_names", "features", "columns", "colnames", "x_names", "gene_names"]:
        if k in D.files:
            names = as_str_list(D[k])
            break

    if names is None or len(names) != X.shape[1]:
        names = [f"x{j}" for j in range(X.shape[1])]

    block_id = None
    for k in ["block_id", "block_ids", "feature_block", "feature_blocks"]:
        if k in D.files:
            block_id = np.asarray(D[k]).reshape(-1).astype(int)
            if len(block_id) != X.shape[1]:
                block_id = None
            break

    return X.astype(np.float64), names, key_used, block_id


def find_cached_corr(dataset_key):
    # First use fig1-generated cache if it exists.
    own_names = {
        "A1/A2": "A1_A2_input_feature_correlation_matrix.csv",
        "gasoline": "gasoline_input_feature_correlation_matrix.csv",
        "riboflavin": "riboflavin_input_feature_correlation_matrix.csv",
        "ames": "ames_input_feature_correlation_matrix.csv",
        "concrete": "concrete_input_feature_correlation_matrix.csv",
        "bike": "bike_input_feature_correlation_matrix.csv",
    }
    own = OUTTAB / own_names.get(dataset_key, "")
    if own.exists():
        return own

    if dataset_key == "A1/A2":
        return None

    tdir = OLD_CORR5 / "tables/input_feature_correlations"
    patterns = {
        "gasoline": [
            tdir / "gasoline_input_feature_correlation_matrix.csv",
            tdir / "gasoline*_input_feature_correlation_matrix.csv",
        ],
        "riboflavin": [
            tdir / "riboflavin_input_feature_correlation_matrix.csv",
            tdir / "riboflavin*_input_feature_correlation_matrix.csv",
        ],
        "ames": [
            tdir / "ames_input_feature_correlation_matrix.csv",
            tdir / "ames*_input_feature_correlation_matrix.csv",
        ],
        "concrete": [
            tdir / "concrete_cleanphys53_input_feature_correlation_matrix.csv",
            tdir / "concrete*_input_feature_correlation_matrix.csv",
        ],
        "bike": [
            tdir / "bike_fullX_hourK1prod_input_feature_correlation_matrix.csv",
            tdir / "bike*_input_feature_correlation_matrix.csv",
        ],
    }[dataset_key]

    for pat in patterns:
        hits = sorted(glob.glob(str(pat)))
        for h in hits:
            p = Path(h)
            if p.exists() and p.stat().st_size > 0:
                return p
    return None


def find_npz_for_dataset(dataset_key):
    if dataset_key == "A1/A2":
        return glob_first([
            ROOT / "results/A1b_UNEQUALbeta_noise0p15_BC_Lasso_MCP_SCAD_R100_Mgrid_260616/data_inputs/*.npz",
            ROOT / "results/A1b*_Mgrid_260616/data_inputs/*.npz",
            ROOT / "results/A1b*/data_inputs/*.npz",
            ROOT / "results/A2_UNEQUALbeta_noise0p45_BC_Lasso_MCP_SCAD_R100_Mgrid_260616/data_inputs/*.npz",
            ROOT / "results/A2*/data_inputs/*.npz",
        ])

    if dataset_key == "gasoline":
        return find_first_existing([
            ROOT / "results/OFFICIAL_extval_BCfwdbwd_restore_R100_50_25_25_large_35_10_15_gas_260615/data_inputs/gasoline_kalivasGASv45/gasoline_kalivasGASv45_M35_R100_extval35_10_15_seed26061525.npz",
            ROOT / "data/processed/gasoline_R100/gasoline_NIR_octane_M48train_resttest_R100_260601.npz",
        ])

    if dataset_key == "riboflavin":
        return find_first_existing([
            ROOT / "potential_official_results/riboflavin_serious_M30_M35_extval_R100_seed50_260616/data_inputs/riboflavin_hdi/riboflavin_hdi_M35_R100_extval35_18_18_seed26061671.npz",
            ROOT / "potential_official_results/riboflavin_extval_R100_M5_10_20_30_25_25_260616/data_inputs/riboflavin_hdi/riboflavin_hdi_M30_R100_extval35_18_18_seed26061671.npz",
            Path("/data/duanx3/vg2bc/notuseddatasets/riboflavin_260513/npz/riboflavin_hdi_raw.npz"),
            Path("/data/duanx3/vg2bc/notuseddatasets/riboflavin_260513/npz/riboflavin_hdi_R50_train56_test15_trainstandardized.npz"),
        ])

    if dataset_key == "ames":
        return find_first_existing([
            ROOT / "potential_official_results/fixedtest30_stress_AmesConcrete_BCVGLasso_260606/data_inputs/ames/ames_fixedtest30_M100_R100_seed26060630_from_full_preprocessed_260606.npz",
            ROOT / "data/processed/ames_clean_onehot_R100/ames_clean_onehot_M100train_resttest_R100_260601.npz",
            ROOT / "data/processed/ames_clean_onehot/ames_clean_onehot_M100train_resttest_R50_260531.npz",
        ])

    if dataset_key == "concrete":
        return find_first_existing([
            ROOT / "potential_official_results/fixedtest30_stress_AmesConcrete_BCVGLasso_260606/data_inputs/concrete_cleanphys53/concrete_cleanphys53_fixedtest30_M100_R100_seed26060630_from_full_preprocessed_260606.npz",
            ROOT / "results/BC_R100_best20init_finegamma_3datasets_260601/data_inputs/concrete_cleanphys53_M100train_resttest_R100_260601.npz",
        ])

    if dataset_key == "bike":
        return find_first_existing([
            ROOT / "results/BikeSharing_fullX_hourK1prod_poly2_R100_260605/data_inputs/bike_only2012_fullX_hourK1prod_poly2_dropw4feature_logcnt_ntrain100_R100_260605.npz",
        ])

    return None


def get_corr(dataset_key):
    cached = find_cached_corr(dataset_key)
    if cached is not None:
        print(f"[{dataset_key}] using cached corr: {cached}")
        C, names = read_corr_csv(cached)
        return C, names, {
            "source_type": "cached_corr_csv",
            "source": str(cached),
            "n": "",
            "N": C.shape[0],
            "dropped": 0,
        }

    npz_path = find_npz_for_dataset(dataset_key)
    if npz_path is None:
        raise FileNotFoundError(f"No input npz found for {dataset_key}")

    print(f"[{dataset_key}] computing corr from npz: {npz_path}")
    X, names, key_used, block_id = extract_X_from_npz(npz_path)
    C, kept = corr_from_X(X)
    names = [names[i] for i in kept]

    if dataset_key == "A1/A2" and block_id is not None:
        block_id_kept = block_id[kept]
        order = np.argsort(block_id_kept, kind="stable")
        C = C[np.ix_(order, order)]
        names = [names[i] for i in order]

    out_csv = OUTTAB / f"{dataset_key.replace('/', '_').replace(' ', '_')}_input_feature_correlation_matrix.csv"
    pd.DataFrame(C, index=names, columns=names).to_csv(out_csv)
    print(f"[{dataset_key}] saved computed corr cache: {out_csv}")

    return C, names, {
        "source_type": "computed_from_npz",
        "source": str(npz_path),
        "X_key": key_used,
        "n": X.shape[0],
        "N": C.shape[0],
        "dropped": X.shape[1] - C.shape[0],
    }


def normalize_name(x):
    return re.sub(r"[^a-z0-9]+", "", str(x).lower())



def original_first_order(dataset_key, C, names):
    """
    Put original/raw predictors first for Concrete and Bike.

    Concrete:
      final p=53 = raw 8 + degree-2 polynomial terms + 9 physical engineered terms.
      Original predictors are exactly the raw 8 variables.

    Bike:
      original sparse predictors are the main-effect pre-engineering predictors after
      preprocessing: numeric main effects plus one-hot main effects. Products,
      powers, interactions, and engineered terms are put after them.
    """
    p = C.shape[0]
    names = [str(x) for x in names]

    def norm(s):
        z = str(s).strip().lower()
        z = re.sub(r"[^a-z0-9]+", "_", z)
        z = re.sub(r"_+", "_", z).strip("_")
        return z

    def save_and_print(dataset_name, orig_idx, reason):
        orig_idx = list(orig_idx)
        out = OUTTAB / f"fig1_{dataset_name}_original_predictors_first_names.csv"
        pd.DataFrame({
            "rank": list(range(len(orig_idx))),
            "old_index": orig_idx,
            "predictor_name": [names[i] for i in orig_idx],
            "normalized_name": [norm(names[i]) for i in orig_idx],
            "reason": reason,
        }).to_csv(out, index=False)

        print("\n" + "=" * 100)
        print(f"[{dataset_name}] ORIGINAL PREDICTORS MOVED TO TOP-LEFT")
        print(f"[{dataset_name}] count = {len(orig_idx)}")
        print(f"[{dataset_name}] saved names: {out}")
        for k, i in enumerate(orig_idx):
            print(f"  {k:02d} old_index={i:4d}  name={names[i]}")
        print("=" * 100 + "\n")

    if dataset_key == "concrete":
        # Exact canonical raw-8 names. Do NOT use substring matching, because
        # engineered names such as water_to_cement also contain raw tokens.
        raw8 = [
            "cement",
            "blast_furnace_slag",
            "fly_ash",
            "water",
            "superplasticizer",
            "coarse_aggregate",
            "fine_aggregate",
            "age",
        ]

        norm_to_idx = {norm(name): i for i, name in enumerate(names)}
        alias = {
            "cement": ["cement"],
            "blast_furnace_slag": ["blast_furnace_slag", "blastfurnaceslag", "slag"],
            "fly_ash": ["fly_ash", "flyash"],
            "water": ["water"],
            "superplasticizer": ["superplasticizer"],
            "coarse_aggregate": ["coarse_aggregate", "coarseaggregate", "coarse_agg"],
            "fine_aggregate": ["fine_aggregate", "fineaggregate", "fine_agg"],
            "age": ["age"],
        }

        orig = []
        for canonical in raw8:
            found = None
            for a in alias[canonical] + [canonical]:
                key = norm(a)
                if key in norm_to_idx:
                    found = norm_to_idx[key]
                    break
            if found is None:
                print(f"WARNING [concrete]: could not find exact raw predictor {canonical}")
            else:
                orig.append(found)

        # If the feature names are generic or exact matching failed, the official
        # construction has raw 8 first in the degree-2 polynomial block.
        if len(orig) != 8:
            print("WARNING [concrete]: exact raw-8 matching failed; falling back to first 8 columns.")
            orig = list(range(min(8, p)))

        # De-duplicate while preserving order.
        seen = set()
        orig = [i for i in orig if not (i in seen or seen.add(i))]

        rest = [i for i in range(p) if i not in set(orig)]
        order = orig + rest
        save_and_print("concrete", orig, "raw_8_original_predictors")
        return C[np.ix_(order, order)], [names[i] for i in order], len(orig), "original_raw8_first"

    if dataset_key == "bike":
        # Original main-effect predictors for the final Bike design.
        # User-confirmed raw 14 before feature engineering to p=81:
        # hr_sin, hr_cos, temp, atemp, hum, windspeed,
        # holiday, workingday, weather2, weather3,
        # weekday_sin, weekday_cos, month_sin, month_cos.
        #
        # In the stored feature names, these appear as:
        # hr_sin1, hr_cos1, temp, atemp, hum, windspeed,
        # holiday, workingday, weathersit_2, weathersit_3,
        # weekday_sin, weekday_cos, month_sin, month_cos.
        wanted_aliases = [
            ["hr_sin1", "hr_sin", "hour_sin1", "hour_sin"],
            ["hr_cos1", "hr_cos", "hour_cos1", "hour_cos"],
            ["temp"],
            ["atemp"],
            ["hum", "humidity"],
            ["windspeed", "wind_speed"],
            ["holiday"],
            ["workingday", "working_day"],
            ["weathersit_2", "weather2", "weather_2", "weathersit2"],
            ["weathersit_3", "weather3", "weather_3", "weathersit3"],
            ["weekday_sin", "weekdaysin", "weekday_sin1"],
            ["weekday_cos", "weekdaycos", "weekday_cos1"],
            ["month_sin", "monthsin", "mnth_sin"],
            ["month_cos", "monthcos", "mnth_cos"],
        ]

        norm_to_idx = {}
        for i, name in enumerate(names):
            z = norm(name)
            if z not in norm_to_idx:
                norm_to_idx[z] = i

        orig = []
        missing = []
        for aliases in wanted_aliases:
            found = None
            for a in aliases:
                z = norm(a)
                if z in norm_to_idx:
                    found = norm_to_idx[z]
                    break
            if found is None:
                missing.append(aliases[0])
            else:
                orig.append(found)

        if missing:
            print("WARNING [bike]: missing expected original predictors:", missing)

        seen = set()
        orig = [i for i in orig if not (i in seen or seen.add(i))]

        if len(orig) != 14:
            print(f"WARNING [bike]: expected 14 original predictors, found {len(orig)}.")
            print("[bike] found names:")
            for i in orig:
                print(f"  old_index={i:4d} name={names[i]}")

        rest = [i for i in range(p) if i not in set(orig)]
        order = orig + rest

        save_and_print("bike", orig, "raw_14_original_main_effect_predictors")
        return C[np.ix_(order, order)], [names[i] for i in order], len(orig), "original_raw14_main_effects_first"

    return C, names, None, "unchanged"


def riboflavin_cluster_order(C, names):
    if not RIBO_CLUSTER_ORDER:
        return C, names, "original_order"

    cache = OUTTAB / "riboflavin_absCorr_hclust_order_all4088.csv"
    if cache.exists():
        odf = pd.read_csv(cache)
        order = odf["order"].to_numpy(dtype=int)
        if len(order) == C.shape[0] and sorted(order.tolist()) == list(range(C.shape[0])):
            print("[riboflavin] using cached hierarchical order:", cache)
            return C[np.ix_(order, order)], [names[i] for i in order], "abs_corr_hclust_cached"

    print("[riboflavin] computing hierarchical order from all 4088 predictors...")
    try:
        from scipy.cluster.hierarchy import linkage, leaves_list
        from scipy.spatial.distance import squareform
    except Exception as e:
        raise RuntimeError("scipy is required for riboflavin hierarchical ordering") from e

    # Use absolute correlation for ordering, but plot signed correlation.
    D = 1.0 - np.abs(C)
    D = np.asarray(D, dtype=np.float64)
    np.fill_diagonal(D, 0.0)
    D = np.clip(D, 0.0, 2.0)

    condensed = squareform(D, checks=False)
    Z = linkage(condensed, method="average")
    order = leaves_list(Z).astype(int)

    pd.DataFrame({
        "rank": np.arange(len(order)),
        "order": order,
        "predictor_name": [names[i] for i in order],
    }).to_csv(cache, index=False)
    print("[riboflavin] saved hierarchical order:", cache)

    return C[np.ix_(order, order)], [names[i] for i in order], "abs_corr_hclust_all4088"


def maybe_order_for_display(dataset_key, C, names):
    raw_n = None

    if dataset_key == "riboflavin":
        C, names, mode = riboflavin_cluster_order(C, names)
        return C, names, raw_n, mode

    if dataset_key in ["concrete", "bike"]:
        C, names, raw_n, mode = original_first_order(dataset_key, C, names)
        return C, names, raw_n, mode

    return C, names, raw_n, "original_order"



def active_positions_from_names(names, active_idx):
    """
    Map true original active predictor indices to displayed heatmap positions.
    If names are x39/x158/etc., use the name map; otherwise fall back to the
    original positions, which is correct for the current A1/A2 cached order.
    """
    pos = []
    name_to_pos = {}
    for k, name in enumerate(names):
        ss = str(name)
        m = re.search(r"(\d+)$", ss)
        if m is not None:
            name_to_pos[int(m.group(1))] = k

    for j in active_idx:
        if j in name_to_pos:
            pos.append(name_to_pos[j])
        else:
            pos.append(j)
    return [p for p in pos if 0 <= p < len(names)]


def draw_block_lines(ax, dataset_key, p, raw_n=None, names=None):
    if dataset_key == "A1/A2" and p == 600:
        block_sizes = [99, 108, 120, 133, 140]
        pos = np.cumsum(block_sizes)[:-1]
        for x in pos:
            ax.axhline(x - 0.5, color="white", lw=0.8, alpha=0.9)
            ax.axvline(x - 0.5, color="white", lw=0.8, alpha=0.9)

        # True active predictors for the A1/A2 synthetic design.
        active_original_idx = [39, 158, 267, 406]
        if names is None:
            active_pos = active_original_idx
        else:
            active_pos = active_positions_from_names(names, active_original_idx)

        # Dots on the diagonal mark the true active predictors.
        ax.scatter(
            active_pos,
            active_pos,
            s=26,
            c="black",
            marker="o",
            edgecolors="white",
            linewidths=0.45,
            zorder=5,
        )

    if dataset_key in ["concrete", "bike"] and raw_n is not None and raw_n > 0 and raw_n < p:
        ax.axhline(raw_n - 0.5, color="black", lw=1.0, alpha=0.9)
        ax.axvline(raw_n - 0.5, color="black", lw=1.0, alpha=0.9)
        # Do not write "original" on the heatmap; explain it in the caption.


def save_final_order_names(dataset_key, names, raw_n, order_mode):
    if dataset_key not in ["concrete", "bike"]:
        return

    out = OUTTAB / f"fig1_{dataset_key}_FINAL_DISPLAY_ORDER_all_predictors.csv"
    df = pd.DataFrame({
        "display_index": np.arange(len(names)),
        "predictor_name": [str(x) for x in names],
        "in_top_left_original_block": [
            bool(raw_n is not None and i < int(raw_n)) for i in range(len(names))
        ],
        "raw_n": "" if raw_n is None else int(raw_n),
        "order_mode": order_mode,
    })
    df.to_csv(out, index=False)

    print("\n" + "=" * 100)
    print(f"[{dataset_key}] FINAL DISPLAY ORDER OF ALL PREDICTORS")
    print(f"[{dataset_key}] p = {len(names)}")
    print(f"[{dataset_key}] top-left original block size raw_n = {raw_n}")
    print(f"[{dataset_key}] saved: {out}")
    for _, r in df.iterrows():
        mark = "ORIGINAL_TOPLEFT" if r["in_top_left_original_block"] else "engineered_or_other"
        print(f"  display_index={int(r['display_index']):3d}  {mark:18s}  {r['predictor_name']}")
    print("=" * 100 + "\n")


def add_panel_letter_outside(fig, ax, label):
    # Place panel labels just outside each axes, not on top of heatmap pixels.
    box = ax.get_position()
    fig.text(
        box.x0 - 0.018,
        box.y1 + 0.006,
        label,
        ha="left",
        va="bottom",
        fontsize=15,
        fontweight="bold",
    )



def fig1_display_N(dataset_key, p):
    """Display predictor count in panel titles."""
    if dataset_key == "ames":
        return 276
    return int(p)


def main():
    manifest_rows = []
    mats = []

    for key, title in PANELS:
        print("\n" + "=" * 100)
        print(key, title)
        print("=" * 100)

        C, names, meta = get_corr(key)
        C, names, raw_n, order_mode = maybe_order_for_display(key, C, names)
        save_final_order_names(key, names, raw_n, order_mode)

        if USE_ABS_CORR:
            Cplot = np.abs(C)
        else:
            Cplot = C

        mats.append((key, title, Cplot, names, raw_n, meta, order_mode))

        manifest_rows.append({
            "panel_key": key,
            "title": title,
            "N": C.shape[0],
            "source_type": meta.get("source_type"),
            "source": meta.get("source"),
            "X_key": meta.get("X_key", ""),
            "n": meta.get("n", ""),
            "dropped": meta.get("dropped", ""),
            "order_mode": order_mode,
            "raw_original_predictor_count_first": "" if raw_n is None else raw_n,
            "use_abs_corr": USE_ABS_CORR,
        })

    manifest = pd.DataFrame(manifest_rows)
    manifest_path = OUTTAB / "fig1_input_correlation_heatmap_manifest_v3_Nlabels_Ames276.csv"
    manifest.to_csv(manifest_path, index=False)
    print("\nSaved manifest:", manifest_path)

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 13,
        "axes.labelsize": 10,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
    })

    fig, axes = plt.subplots(2, 3, figsize=(13.8, 8.8), constrained_layout=False)
    axes = axes.ravel()

    vmin, vmax = (0.0, 1.0) if USE_ABS_CORR else (-1.0, 1.0)
    cmap = "viridis" if USE_ABS_CORR else "coolwarm"

    panel_letters = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)"]
    im = None

    for ax, letter, item in zip(axes, panel_letters, mats):
        key, title, C, names, raw_n, meta, order_mode = item

        im = ax.imshow(
            C,
            vmin=vmin,
            vmax=vmax,
            cmap=cmap,
            interpolation="nearest",
            origin="upper",
            aspect="auto",
            rasterized=True,
        )

        p = C.shape[0]
        ax.set_title(f"{title} (N={fig1_display_N(key, p)})", pad=6)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("predictor index")
        ax.set_ylabel("predictor index")
        draw_block_lines(ax, key, p, raw_n=raw_n, names=names)

    # Leave space for outside panel labels and top colorbar.
    fig.subplots_adjust(
        left=0.070,
        right=0.985,
        top=0.855,
        bottom=0.070,
        wspace=0.20,
        hspace=0.34,
    )

    # Panel letters outside heatmaps, after layout is finalized.
    for ax, letter in zip(axes, panel_letters):
        add_panel_letter_outside(fig, ax, letter)

    # Top colorbar, independent of subplot grid, no overlap.
    cax = fig.add_axes([0.245, 0.920, 0.515, 0.024])
    cbar = fig.colorbar(im, cax=cax, orientation="horizontal")
    cbar.set_label("|Pearson correlation|" if USE_ABS_CORR else "Pearson correlation", labelpad=2)
    cbar.ax.xaxis.set_label_position("top")
    cbar.ax.xaxis.set_ticks_position("bottom")

    suffix = "abs" if USE_ABS_CORR else "signed"
    out_png = OUTFIG / f"fig1_6panel_input_correlation_heatmaps_{suffix}_v2.png"
    out_pdf = OUTFIG / f"fig1_6panel_input_correlation_heatmaps_{suffix}_v2.pdf"
    out_svg = OUTFIG / f"fig1_6panel_input_correlation_heatmaps_{suffix}_v2.svg"

    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_svg, bbox_inches="tight")
    plt.close(fig)

    print("saved:", out_png)
    print("saved:", out_pdf)
    print("saved:", out_svg)

    final_png = FINAL_FIG_DIR / "fig1.png"
    final_pdf = FINAL_FIG_DIR / "fig1.pdf"
    final_svg = FINAL_FIG_DIR / "fig1.svg"

    shutil.copy2(out_png, final_png)
    shutil.copy2(out_pdf, final_pdf)
    shutil.copy2(out_svg, final_svg)

    print("copied:", final_png)
    print("copied:", final_pdf)
    print("copied:", final_svg)

    readme = FINAL_FIG_DIR / "README_fig1_generation.txt"
    with open(readme, "a") as f:
        f.write("\n" + "=" * 100 + "\n")
        f.write(f"Timestamp: {datetime.now().isoformat(timespec='seconds')}\n")
        f.write("Figure: fig1 input-predictor correlation heatmaps, patched v2.\n")
        f.write(f"Script: {__file__}\n")
        f.write(f"Output root: {FIG1ROOT}\n")
        f.write(f"Final PNG: {final_png}\n")
        f.write(f"Final PDF: {final_pdf}\n")
        f.write(f"Final SVG: {final_svg}\n")
        f.write(f"Manifest: {manifest_path}\n")
        f.write("Patch notes:\n")
        f.write("  1. Panel letters placed outside heatmap axes.\n")
        f.write("  2. Colorbar moved to top of figure.\n")
        f.write("  3. Concrete and Bike ordered with original predictors first, followed by engineered predictors.\n")
        f.write("  4. Riboflavin reordered by hierarchical clustering of absolute correlations using all 4088 predictors.\n")
        f.write("  5. A1 and A2 share one synthetic-design panel because they differ only in noise level.\n")

    print("updated README:", readme)


if __name__ == "__main__":
    main()
