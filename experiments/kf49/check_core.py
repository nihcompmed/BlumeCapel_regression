#!/usr/bin/env python3
"""Fast algebra and initialization checks for Task010."""

from __future__ import annotations

import json

import numpy as np
import torch

from blumecapel.kf49_variational import (
    FINITE_BC, PINNED_BC, VG_POS_MATCHED,
    delta_from_pplus, evaluate_objective, initialize_parameters, pplus_from_delta,
)


def main() -> None:
    torch.manual_seed(260923)
    X = torch.randn((3, 11, 7), dtype=torch.float32)
    y = torch.randn((3, 11), dtype=torch.float32)
    a = torch.randn((3, 7), dtype=torch.float32)
    b = torch.randn((3, 7), dtype=torch.float32)
    common = dict(gamma=0.7, delta=0.0, w_floor=0.01, w_floor_tau=0.001, eps=1e-12)
    pinned = evaluate_objective(PINNED_BC, X, y, {"a": a, "b": b}, **common)
    matched = evaluate_objective(VG_POS_MATCHED, X, y, {"a": a, "b": b}, **common)
    endpoint_loss_difference = float(torch.max(torch.abs(pinned["loss_vec"] - matched["loss_vec"])))
    endpoint_effective_difference = float(torch.max(torch.abs(pinned["eff"] - matched["eff"])))
    if endpoint_loss_difference != 0.0 or endpoint_effective_difference != 0.0:
        raise AssertionError("BC p=1 and parameterization-matched positive VG diverged")

    decomposition_difference = float(torch.max(torch.abs(
        pinned["loss_vec"] - (
            pinned["data_term"] + pinned["occupancy_negative_entropy"]
            + pinned["sign_negative_entropy"] + pinned["prior_term"]
        )
    )))
    if decomposition_difference > 1e-6:
        raise AssertionError("Objective decomposition failed")
    if float(torch.max(torch.abs(pinned["sign_negative_entropy"]))) != 0.0:
        raise AssertionError("Pinned-positive sign entropy is not zero")

    initialization_means = {}
    device = torch.device("cpu")
    for p_plus in (0.3, 0.5, 0.8, 0.95, 0.99):
        parameters = initialize_parameters(
            FINITE_BC, 256, 7, device, p_plus=p_plus,
            finite_bc_initialization="prior_centered",
        )
        mean_p = float(torch.mean(torch.sigmoid(parameters["c"])))
        initialization_means[f"{p_plus:g}"] = mean_p
        if abs(mean_p - p_plus) > 0.015:
            raise AssertionError(f"Prior-centered initialization missed {p_plus}: {mean_p}")
        recovered = pplus_from_delta(delta_from_pplus(p_plus))
        if not np.isclose(recovered, p_plus, atol=1e-14):
            raise AssertionError("delta/p_plus round trip failed")

    print(json.dumps({
        "status": "passed",
        "p1_matched_loss_max_abs_diff": endpoint_loss_difference,
        "p1_matched_eff_max_abs_diff": endpoint_effective_difference,
        "objective_decomposition_max_abs_diff": decomposition_difference,
        "prior_centered_initial_p_means": initialization_means,
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
