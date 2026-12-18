#!/usr/bin/env python3
"""Re-express completed Task010 prediction errors as manuscript NRMSE.

This is post-processing only.  For every response replicate and rolling
test fold, the manuscript metric is

    ||y_test - yhat_test||_2 / ||y_test||_2

which equals the archived ordinary RMSE divided by RMS(y_test).  The same
conversion is applied to validation error for documentation.  Because the
validation denominator is constant across candidates within a fold, this
normalization cannot change which candidate minimizes validation error.
"""

from __future__ import annotations

from blumecapel.paths import ROOT
import argparse
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DISPLAY = {
    "vg_signed": "signed VG",
    "bc_delta_pplus0p3": r"BC $P_+=0.30$",
    "bc_delta_pplus0p5": r"BC $P_+=0.50$",
    "bc_delta_pplus0p7": r"BC $P_+=0.70$",
    "bc_delta_pplus0p8": r"BC $P_+=0.80$",
    "bc_delta_pplus0p9": r"BC $P_+=0.90$",
    "bc_delta_pplus0p95": r"BC $P_+=0.95$",
    "bc_delta_pplus0p99": r"BC $P_+=0.99$",
    "bc_p1": r"BC $p=1$",
    "vg_positive_matched": r"VG matched $w\geq0$",
    "vg_positive_hard": r"VG hard $w\geq0$",
    "vg_positive_softplus": "VG softplus",
}

FINITE_PRIORS = {
    "bc_delta_pplus0p3": 0.30,
    "bc_delta_pplus0p5": 0.50,
    "bc_delta_pplus0p7": 0.70,
    "bc_delta_pplus0p8": 0.80,
    "bc_delta_pplus0p9": 0.90,
    "bc_delta_pplus0p95": 0.95,
    "bc_delta_pplus0p99": 0.99,
}

PAIR_KEYS = [
    "target_r2",
    "response_replicate",
    "train_months",
    "K",
    "fold",
]


def configure_matplotlib() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.2,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def save_figure(figure: plt.Figure, output_dir: Path, stem: str) -> None:
    for suffix in ("png", "pdf"):
        figure.savefig(
            output_dir / f"{stem}.{suffix}",
            dpi=300,
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(figure)


def require_columns(frame: pd.DataFrame, columns: Iterable[str]) -> None:
    missing = sorted(set(columns).difference(frame.columns))
    if missing:
        raise KeyError(f"Selected-fold table is missing columns: {missing}")


def add_normalized_errors(
    frame: pd.DataFrame,
    Y: np.ndarray,
    validation_months: int,
    test_months: int,
) -> pd.DataFrame:
    result = frame.copy()
    require_columns(result, (
        "r2_index", "response_replicate", "test_start_index",
        "validation_rmse", "test_rmse", "oracle_test_rmse",
    ))

    # Compute denominators once for every unique response/fold combination.
    denominator_map: Dict[Tuple[int, int, int], Tuple[float, float]] = {}
    unique = result[["r2_index", "response_replicate", "test_start_index"]].drop_duplicates()
    for row in unique.itertuples(index=False):
        r2_index = int(row.r2_index)
        replicate = int(row.response_replicate)
        start = int(row.test_start_index)
        y = np.asarray(Y[r2_index, replicate], dtype=np.float64)
        validation = y[start - validation_months:start]
        test = y[start:start + test_months]
        if len(validation) != validation_months or len(test) != test_months:
            raise RuntimeError(
                f"Incomplete response window for r2={r2_index}, replicate={replicate}, "
                f"test_start={start}"
            )
        validation_rms = float(np.sqrt(np.mean(validation * validation)))
        test_rms = float(np.sqrt(np.mean(test * test)))
        if validation_rms <= 1.0e-15 or test_rms <= 1.0e-15:
            raise RuntimeError("A validation or test response has numerically zero RMS")
        denominator_map[(r2_index, replicate, start)] = (validation_rms, test_rms)

    validation_rms_values: List[float] = []
    test_rms_values: List[float] = []
    for row in result[["r2_index", "response_replicate", "test_start_index"]].itertuples(
        index=False
    ):
        validation_rms, test_rms = denominator_map[
            (int(row.r2_index), int(row.response_replicate), int(row.test_start_index))
        ]
        validation_rms_values.append(validation_rms)
        test_rms_values.append(test_rms)

    result["validation_response_rms"] = validation_rms_values
    result["test_response_rms"] = test_rms_values
    result["validation_nrmse"] = (
        result["validation_rmse"] / result["validation_response_rms"]
    )
    result["test_nrmse"] = result["test_rmse"] / result["test_response_rms"]
    result["oracle_test_nrmse"] = (
        result["oracle_test_rmse"] / result["test_response_rms"]
    )

    expected = np.sqrt(
        (result["test_rmse"] ** 2 * float(test_months))
        / (result["test_response_rms"] ** 2 * float(test_months))
    )
    if not np.allclose(result["test_nrmse"], expected, atol=1.0e-14, rtol=1.0e-13):
        raise AssertionError("NRMSE identity audit failed")
    return result


def aggregate_by_response(
    frame: pd.DataFrame,
    group_columns: Sequence[str],
    value_columns: Sequence[str],
) -> pd.DataFrame:
    per_response = frame.groupby(
        list(group_columns) + ["response_replicate"], as_index=False
    )[list(value_columns)].mean()
    rows: List[Dict[str, object]] = []
    for keys, part in per_response.groupby(list(group_columns), sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        output: Dict[str, object] = dict(zip(group_columns, keys))
        output["n_response_replicates"] = int(len(part))
        for value in value_columns:
            values = part[value].dropna().to_numpy(dtype=float)
            output[f"mean_{value}"] = float(np.mean(values)) if len(values) else np.nan
            output[f"se_{value}"] = (
                float(np.std(values, ddof=1) / math.sqrt(len(values)))
                if len(values) > 1 else np.nan
            )
        rows.append(output)
    return pd.DataFrame(rows)


def summarize(frame: pd.DataFrame) -> pd.DataFrame:
    return aggregate_by_response(
        frame,
        ("analysis_label", "target_r2", "train_months", "K"),
        ("test_nrmse", "test_rmse", "coefficient_l2_error", "support_f1", "negative_mass"),
    )


def paired_against(frame: pd.DataFrame, comparator: str) -> pd.DataFrame:
    comparator_frame = frame.loc[
        frame["analysis_label"] == comparator,
        PAIR_KEYS + ["test_nrmse"],
    ].rename(columns={"test_nrmse": "comparator_test_nrmse"})
    if comparator_frame.empty:
        raise RuntimeError(f"Comparator {comparator!r} is absent")
    merged = frame.merge(comparator_frame, on=PAIR_KEYS, how="inner", validate="many_to_one")
    merged["delta_test_nrmse"] = (
        merged["test_nrmse"] - merged["comparator_test_nrmse"]
    )
    per_response = merged.groupby(
        ["analysis_label", "target_r2", "train_months", "K", "response_replicate"],
        as_index=False,
    ).agg(
        paired_folds=("fold", "count"),
        delta_test_nrmse=("delta_test_nrmse", "mean"),
    )
    rows: List[Dict[str, object]] = []
    for keys, part in per_response.groupby(
        ["analysis_label", "target_r2", "train_months", "K"], sort=True
    ):
        row = dict(zip(
            ("analysis_label", "target_r2", "train_months", "K"), keys
        ))
        values = part["delta_test_nrmse"].to_numpy(dtype=float)
        row.update({
            "comparator": comparator,
            "n_response_replicates": int(len(part)),
            "mean_paired_folds_per_response": float(part["paired_folds"].mean()),
            "mean_delta_test_nrmse": float(np.mean(values)),
            "se_delta_test_nrmse": (
                float(np.std(values, ddof=1) / math.sqrt(len(values)))
                if len(values) > 1 else np.nan
            ),
        })
        row["ci95_low_delta_test_nrmse"] = (
            row["mean_delta_test_nrmse"] - 1.96 * row["se_delta_test_nrmse"]
        )
        row["ci95_high_delta_test_nrmse"] = (
            row["mean_delta_test_nrmse"] + 1.96 * row["se_delta_test_nrmse"]
        )
        rows.append(row)
    return pd.DataFrame(rows)


def plot_curves(summary: pd.DataFrame, output_dir: Path, true_k: int) -> None:
    months_values = sorted(int(value) for value in summary["train_months"].unique())
    r2_values = sorted((float(value) for value in summary["target_r2"].unique()), reverse=True)
    figure, axes = plt.subplots(
        len(months_values), len(r2_values),
        figsize=(6.5 * len(r2_values), 4.6 * len(months_values)),
        squeeze=False,
        sharex=True,
    )
    labels_present = set(summary["analysis_label"])
    labels = [(key, value) for key, value in DISPLAY.items() if key in labels_present]
    colors = plt.cm.tab10(np.linspace(0.0, 1.0, len(labels)))
    markers = ["o", "s", "^", "D", "v", "P", "X", "h"]
    styles = {
        key: dict(
            color=colors[index], marker=markers[index % len(markers)],
            linewidth=1.7, markersize=4,
        )
        for index, (key, _) in enumerate(labels)
    }
    for row_index, months in enumerate(months_values):
        for column_index, r2 in enumerate(r2_values):
            axis = axes[row_index, column_index]
            for label, pretty in labels:
                part = summary[
                    (summary["analysis_label"] == label)
                    & np.isclose(summary["target_r2"], r2)
                    & (summary["train_months"] == months)
                ].sort_values("K")
                if part.empty:
                    continue
                axis.errorbar(
                    part["K"], part["mean_test_nrmse"],
                    yerr=1.96 * part["se_test_nrmse"],
                    label=pretty, capsize=2, **styles[label],
                )
            axis.axvline(true_k, color="0.35", linestyle=":", linewidth=1.1)
            axis.set_title(fr"$M={months}$ months, target $R^2={r2:.2f}$")
            axis.set_xlabel(r"Natural realized $K_{\mathrm{hard}}$")
            axis.set_ylabel(r"Normalized RMSE $\|y-\widehat y\|_2/\|y\|_2$")
            axis.set_xticks(range(1, int(summary["K"].max()) + 1))
            axis.grid(alpha=0.22)
    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, legend_labels, loc="upper center", ncol=4, frameon=False)
    figure.tight_layout(rect=(0, 0, 1, 0.90))
    save_figure(figure, output_dir, "task010_test_normalized_rmse")


def plot_true_k_signprior(
    paired_signed: pd.DataFrame,
    output_dir: Path,
    true_k: int,
) -> None:
    relevant = paired_signed[
        (paired_signed["K"] == true_k)
        & paired_signed["analysis_label"].isin(set(FINITE_PRIORS) | {"bc_p1"})
    ]
    conditions = sorted(
        {(float(row.target_r2), int(row.train_months)) for row in relevant.itertuples()},
        key=lambda value: (value[0], value[1]),
    )
    figure, axes = plt.subplots(2, 2, figsize=(11.4, 7.7), sharex=True, sharey=True)
    for axis, (r2, months) in zip(axes.ravel(), conditions):
        part = relevant[
            np.isclose(relevant["target_r2"], r2)
            & (relevant["train_months"] == months)
        ]
        xs: List[float] = []
        means: List[float] = []
        errors: List[float] = []
        for label, p_plus in sorted(FINITE_PRIORS.items(), key=lambda value: value[1]):
            row = part[part["analysis_label"] == label]
            if len(row) != 1:
                raise RuntimeError(f"Missing {label}, R2={r2}, M={months}, K={true_k}")
            xs.append(p_plus)
            means.append(float(row.iloc[0]["mean_delta_test_nrmse"]))
            errors.append(1.96 * float(row.iloc[0]["se_delta_test_nrmse"]))
        axis.axhline(0.0, color="0.35", linestyle="--", linewidth=1.0)
        axis.axvline(0.5, color="0.75", linestyle=":", linewidth=1.0)
        axis.errorbar(xs, means, yerr=errors, marker="o", capsize=3, label="finite BC")
        p1 = part[part["analysis_label"] == "bc_p1"]
        if len(p1) == 1:
            axis.errorbar(
                [1.0], [float(p1.iloc[0]["mean_delta_test_nrmse"])],
                yerr=[1.96 * float(p1.iloc[0]["se_delta_test_nrmse"])],
                marker="D", linewidth=0, elinewidth=1.5, capsize=3,
                color="#CC79A7", label=r"BC $p=1$",
            )
        axis.set_title(fr"$R^2={r2:.1f}$, $M={months}$ months")
        axis.set_xlabel(r"Prior probability $P(+\mid\mathrm{active})$")
        axis.set_ylabel(r"Paired $\Delta$ normalized RMSE (method $-$ signed VG)")
        axis.grid(axis="y", alpha=0.25)
    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, legend_labels, loc="upper center", ncol=2, frameon=False)
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    save_figure(figure, output_dir, "task010_trueK5_normalized_rmse_signprior")


def plot_true_k_direct(direct: pd.DataFrame, output_dir: Path) -> None:
    conditions = sorted(
        {(float(row.target_r2), int(row.train_months)) for row in direct.itertuples()},
        key=lambda value: (value[0], value[1]),
    )
    y = np.arange(len(conditions), dtype=float)[::-1]
    condition_labels = [fr"$R^2={r2:.1f}$, $M={months}$" for r2, months in conditions]
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(12.2, 5.4), gridspec_kw={"width_ratios": (0.9, 1.3)}
    )

    def values_for(comparator: str) -> Tuple[np.ndarray, np.ndarray]:
        means: List[float] = []
        errors: List[float] = []
        for r2, months in conditions:
            row = direct[
                (direct["comparator"] == comparator)
                & np.isclose(direct["target_r2"], r2)
                & (direct["train_months"] == months)
            ]
            if len(row) != 1:
                raise RuntimeError(
                    f"Expected one direct comparison for {comparator}, R2={r2}, M={months}"
                )
            means.append(float(row.iloc[0]["mean_delta_test_nrmse"]))
            errors.append(1.96 * float(row.iloc[0]["se_delta_test_nrmse"]))
        return np.asarray(means), np.asarray(errors)

    signed_mean, signed_error = values_for("vg_signed")
    left.axvline(0.0, color="0.35", linestyle="--", linewidth=1.0)
    left.errorbar(
        signed_mean, y, xerr=signed_error, fmt="o", capsize=3,
        color="#0072B2", linewidth=1.7,
    )
    left.set_yticks(y, condition_labels)
    left.set_title(r"BC $P_+=0.99$ versus signed VG")
    left.set_xlabel(r"Paired $\Delta$ normalized RMSE")
    left.set_ylabel("Semi-synthetic regime")
    left.grid(axis="x", alpha=0.25)

    controls = (
        ("bc_delta_pplus0p5", r"BC $P_+=0.50$", "#0072B2", "o", -0.24),
        ("bc_p1", r"BC $p=1$", "#CC79A7", "D", -0.08),
        ("vg_positive_hard", r"VG: hard $w\geq0$", "#D55E00", "s", 0.08),
        ("vg_positive_softplus", "VG: softplus", "#009E73", "^", 0.24),
    )
    right.axvline(0.0, color="0.35", linestyle="--", linewidth=1.0)
    for comparator, label, color, marker, offset in controls:
        means, errors = values_for(comparator)
        right.errorbar(
            means, y + offset, xerr=errors, fmt=marker, capsize=3,
            color=color, linewidth=1.6, label=label,
        )
    right.set_yticks(y, condition_labels)
    right.set_title(r"BC $P_+=0.99$ versus controls")
    right.set_xlabel(r"Paired $\Delta$ normalized RMSE")
    right.grid(axis="x", alpha=0.25)
    right.legend(loc="best", frameon=False)
    figure.text(
        0.5, 0.01,
        r"Negative values favor BC $P_+=0.99$; intervals are paired 95% CIs across response replicates.",
        ha="center", va="bottom", fontsize=9.2, color="0.35",
    )
    figure.tight_layout(rect=(0, 0.05, 1, 1), w_pad=3.2)
    save_figure(figure, output_dir, "task010_trueK5_normalized_rmse_direct_comparisons")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared", default=str(ROOT / "data/kf49/inputs.npz"))
    parser.add_argument("--config", default=str(ROOT / "experiments/kf49/bc_production.json"))
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    config = json.loads(Path(args.config).read_text())
    input_dir = Path(args.input_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    selected_path = input_dir / "selected_fold_results.csv"
    if not selected_path.is_file():
        raise FileNotFoundError(selected_path)
    with np.load(args.prepared, allow_pickle=False) as data:
        Y = np.asarray(data["Y"], dtype=np.float64)
        support_indices = np.asarray(data["support_indices"], dtype=np.int64)

    frame = pd.read_csv(selected_path)
    normalized = add_normalized_errors(
        frame,
        Y,
        int(config["validation_months"]),
        int(config["test_months"]),
    )
    summary = summarize(normalized)
    paired_signed = paired_against(normalized, "vg_signed")
    true_k = int(len(support_indices))
    true_k_summary = summary[summary["K"] == true_k].copy()

    direct_parts = []
    for comparator in (
        "vg_signed", "bc_delta_pplus0p5", "bc_p1",
        "vg_positive_hard", "vg_positive_softplus",
    ):
        part = paired_against(normalized, comparator)
        part = part[
            (part["analysis_label"] == "bc_delta_pplus0p99")
            & (part["K"] == true_k)
        ]
        direct_parts.append(part)
    direct = pd.concat(direct_parts, ignore_index=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    normalized.to_csv(output_dir / "selected_fold_results_normalized_rmse.csv", index=False)
    summary.to_csv(output_dir / "normalized_rmse_summary.csv", index=False)
    paired_signed.to_csv(output_dir / "paired_normalized_rmse_vs_signed_vg.csv", index=False)
    true_k_summary.to_csv(output_dir / "trueK5_normalized_rmse_summary.csv", index=False)
    direct.to_csv(output_dir / "trueK5_normalized_rmse_direct_pairwise.csv", index=False)

    configure_matplotlib()
    plot_curves(summary, output_dir, true_k)
    plot_true_k_signprior(paired_signed, output_dir, true_k)
    plot_true_k_direct(direct, output_dir)

    metadata = {
        "primary_prediction_metric": "sqrt(sum((y-yhat)^2)/sum(y^2))",
        "conversion": "archived RMSE divided by fold-specific RMS(y)",
        "candidate_selection_changed": False,
        "reason_selection_unchanged": (
            "Within each validation fold, RMS(y_validation) is a positive constant shared "
            "by all candidates, so RMSE and normalized RMSE have the same argmin."
        ),
        "fold_aggregation": "folds averaged within response replicate",
        "uncertainty": "SE and normal 95% CI across response-replicate means",
        "true_K": true_k,
    }
    (output_dir / "normalized_rmse_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n"
    )

    print(f"WROTE {output_dir}")
    print("\nTRUE-K NORMALIZED-RMSE SUMMARY")
    columns = [
        "analysis_label", "target_r2", "train_months",
        "mean_test_nrmse", "se_test_nrmse",
    ]
    print(true_k_summary[columns].sort_values(
        ["target_r2", "train_months", "mean_test_nrmse"]
    ).to_string(index=False, float_format=lambda value: f"{value:.7g}"))
    print("\nP(+|active)=0.99 DIRECT PAIRED COMPARISONS")
    direct_columns = [
        "comparator", "target_r2", "train_months",
        "mean_delta_test_nrmse", "se_delta_test_nrmse",
        "ci95_low_delta_test_nrmse", "ci95_high_delta_test_nrmse",
    ]
    print(direct[direct_columns].sort_values(
        ["target_r2", "train_months", "comparator"]
    ).to_string(index=False, float_format=lambda value: f"{value:.7g}"))


if __name__ == "__main__":
    main()
