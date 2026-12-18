#!/usr/bin/env python3
"""Profiled-noise BC/VG objectives for batched rolling regressions.

Each batch row is an independent regression with its own design matrix.  This
is the same variational objective used in Task007; only the tensor layout is
generalized from a shared design matrix to ``X[batch, observation, feature]``.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F


FINITE_BC = "bc_delta"
PINNED_BC = "bc_p1"
VG_SIGNED = "vg_signed"
VG_POS_MATCHED = "vg_positive_matched"
VG_POS_HARD = "vg_positive_hard"
VG_POS_SOFTPLUS = "vg_positive_softplus"

ALL_METHODS = (
    FINITE_BC,
    PINNED_BC,
    VG_SIGNED,
    VG_POS_MATCHED,
    VG_POS_HARD,
    VG_POS_SOFTPLUS,
)


def delta_from_pplus(p_plus: float) -> float:
    """Return delta for P(sign=+ | active)=1/(1+exp(2 delta))."""
    p = float(p_plus)
    if not 0.0 < p < 1.0:
        raise ValueError("p_plus must be strictly between zero and one")
    return 0.5 * math.log((1.0 - p) / p)


def pplus_from_delta(delta: float) -> float:
    x = 2.0 * float(delta)
    if x >= 0:
        z = math.exp(-x)
        return z / (1.0 + z)
    z = math.exp(x)
    return 1.0 / (1.0 + z)


def smooth_floor_magnitude(b: torch.Tensor, w_floor: float, tau: float) -> torch.Tensor:
    w_raw = F.softplus(b)
    return float(w_floor) + float(tau) * F.softplus(
        (w_raw - float(w_floor)) / float(tau)
    )


def _profiled_data_term(
    X: torch.Tensor,
    y: torch.Tensor,
    eff: torch.Tensor,
    variance: torch.Tensor,
    eps: float,
) -> Dict[str, torch.Tensor]:
    if X.ndim != 3 or y.ndim != 2 or eff.ndim != 2:
        raise ValueError("Expected X[B,M,N], y[B,M], eff[B,N]")
    prediction = torch.einsum("bmn,bn->bm", X, eff)
    residual = y - prediction
    rss = torch.sum(residual * residual, dim=1)
    x2_sum = torch.sum(X * X, dim=1)
    varcorr = torch.sum(variance * x2_sum, dim=1)
    fit_total = rss + varcorr + float(eps)
    n_obs = int(X.shape[1])
    data = 0.5 * float(n_obs) * torch.log(fit_total)
    return {
        "data": data,
        "rss": rss,
        "varcorr": varcorr,
        "fit_total": fit_total,
        "profiled_beta": float(n_obs) / fit_total,
        "prediction": prediction,
    }


def _binary_negative_entropy(prob: torch.Tensor, eps: float) -> torch.Tensor:
    return prob * torch.log(prob + float(eps)) + (1.0 - prob) * torch.log(
        1.0 - prob + float(eps)
    )


def evaluate_objective(
    method: str,
    X: torch.Tensor,
    y: torch.Tensor,
    params: Dict[str, torch.Tensor],
    gamma: float,
    delta: float,
    w_floor: float,
    w_floor_tau: float,
    eps: float,
) -> Dict[str, torch.Tensor]:
    if method not in ALL_METHODS:
        raise ValueError(f"Unknown method: {method}")

    if method == FINITE_BC:
        m = torch.sigmoid(params["a"])
        p = torch.sigmoid(params["c"])
        q = 2.0 * p - 1.0
        w = smooth_floor_magnitude(params["b"], w_floor, w_floor_tau)
        alpha = m * q
        eff = w * alpha
        variance = (m - alpha * alpha) * w * w
        data = _profiled_data_term(X, y, eff, variance, eps)
        occupancy_negative_entropy = torch.sum(_binary_negative_entropy(m, eps), dim=1)
        sign_negative_entropy = torch.sum(m * _binary_negative_entropy(p, eps), dim=1)
        negative_entropy = occupancy_negative_entropy + sign_negative_entropy
        log_2cosh = float(np.logaddexp(float(delta), -float(delta)))
        prior = (float(gamma) + log_2cosh) * torch.sum(m, dim=1)
        prior += float(delta) * torch.sum(m * q, dim=1)
        loss_vec = data["data"] + negative_entropy + prior
        k_soft = torch.sum(torch.abs(alpha), dim=1)

    elif method in (PINNED_BC, VG_POS_MATCHED):
        m = torch.sigmoid(params["a"])
        p = torch.ones_like(m)
        w = smooth_floor_magnitude(params["b"], w_floor, w_floor_tau)
        eff = w * m
        variance = m * (1.0 - m) * w * w
        data = _profiled_data_term(X, y, eff, variance, eps)
        occupancy_negative_entropy = torch.sum(_binary_negative_entropy(m, eps), dim=1)
        sign_negative_entropy = torch.zeros_like(occupancy_negative_entropy)
        negative_entropy = occupancy_negative_entropy
        prior = float(gamma) * torch.sum(m, dim=1)
        loss_vec = data["data"] + negative_entropy + prior
        k_soft = torch.sum(m, dim=1)

    elif method == VG_SIGNED:
        m = torch.sigmoid(params["a"])
        p = torch.full_like(m, float("nan"))
        w = params["w"]
        eff = w * m
        variance = m * (1.0 - m) * w * w
        data = _profiled_data_term(X, y, eff, variance, eps)
        occupancy_negative_entropy = torch.sum(_binary_negative_entropy(m, eps), dim=1)
        sign_negative_entropy = torch.zeros_like(occupancy_negative_entropy)
        negative_entropy = occupancy_negative_entropy
        prior = float(gamma) * torch.sum(m, dim=1)
        loss_vec = data["data"] + negative_entropy + prior
        k_soft = torch.sum(m, dim=1)

    elif method == VG_POS_HARD:
        m = torch.sigmoid(params["a"])
        p = torch.ones_like(m)
        w = torch.clamp(params["w"], min=0.0)
        eff = w * m
        variance = m * (1.0 - m) * w * w
        data = _profiled_data_term(X, y, eff, variance, eps)
        occupancy_negative_entropy = torch.sum(_binary_negative_entropy(m, eps), dim=1)
        sign_negative_entropy = torch.zeros_like(occupancy_negative_entropy)
        negative_entropy = occupancy_negative_entropy
        prior = float(gamma) * torch.sum(m, dim=1)
        loss_vec = data["data"] + negative_entropy + prior
        k_soft = torch.sum(m, dim=1)

    else:  # VG_POS_SOFTPLUS
        m = torch.sigmoid(params["a"])
        p = torch.ones_like(m)
        w = F.softplus(params["b"])
        eff = w * m
        variance = m * (1.0 - m) * w * w
        data = _profiled_data_term(X, y, eff, variance, eps)
        occupancy_negative_entropy = torch.sum(_binary_negative_entropy(m, eps), dim=1)
        sign_negative_entropy = torch.zeros_like(occupancy_negative_entropy)
        negative_entropy = occupancy_negative_entropy
        prior = float(gamma) * torch.sum(m, dim=1)
        loss_vec = data["data"] + negative_entropy + prior
        k_soft = torch.sum(m, dim=1)

    return {
        "loss": torch.sum(loss_vec),
        "loss_vec": loss_vec,
        "mean_loss": torch.mean(loss_vec),
        "m": m,
        "p": p,
        "w": w,
        "eff": eff,
        "k_soft": k_soft,
        "rss": data["rss"],
        "varcorr": data["varcorr"],
        "profiled_beta": data["profiled_beta"],
        "data_term": data["data"],
        "occupancy_negative_entropy": occupancy_negative_entropy,
        "sign_negative_entropy": sign_negative_entropy,
        "prior_term": prior,
    }


def initialize_parameters(
    method: str,
    batch: int,
    features: int,
    device: torch.device,
    p_plus: Optional[float] = None,
    finite_bc_initialization: str = "prior_centered",
):
    shape = (int(batch), int(features))

    def uniform(scale: float = 0.2) -> torch.nn.Parameter:
        return torch.nn.Parameter(-scale + 2.0 * scale * torch.rand(shape, device=device))

    if method == FINITE_BC:
        if finite_bc_initialization not in ("neutral", "prior_centered"):
            raise ValueError(f"Unknown finite-BC initialization: {finite_bc_initialization}")
        if finite_bc_initialization == "neutral":
            c = uniform()
        else:
            if p_plus is None or not 0.0 < float(p_plus) < 1.0:
                raise ValueError("prior-centered finite BC requires 0 < p_plus < 1")
            center = math.log(float(p_plus) / (1.0 - float(p_plus)))
            c = torch.nn.Parameter(center - 0.2 + 0.4 * torch.rand(shape, device=device))
        return {"b": uniform(), "a": uniform(), "c": c}
    if method in (PINNED_BC, VG_POS_MATCHED):
        return {"b": uniform(), "a": uniform()}
    if method == VG_SIGNED:
        return {"w": torch.nn.Parameter(torch.randn(shape, device=device)), "a": uniform()}
    if method == VG_POS_HARD:
        return {"w": torch.nn.Parameter(torch.abs(torch.randn(shape, device=device))), "a": uniform()}
    if method == VG_POS_SOFTPLUS:
        target = torch.clamp(torch.abs(torch.randn(shape, device=device)), min=1e-4)
        return {"b": torch.nn.Parameter(target + torch.log(-torch.expm1(-target))), "a": uniform()}
    raise ValueError(f"Unknown method: {method}")


def trainable_tensors(params: Dict[str, torch.Tensor]) -> List[torch.Tensor]:
    return [value for value in params.values() if value.requires_grad]


def clamp_parameters(method: str, params: Dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        if "a" in params:
            params["a"].clamp_(-20.0, 20.0)
        if "c" in params:
            params["c"].clamp_(-20.0, 20.0)
        if "b" in params:
            params["b"].clamp_(-30.0, 30.0)
        if "w" in params:
            if method == VG_POS_HARD:
                params["w"].clamp_(0.0, 100.0)
            else:
                params["w"].clamp_(-100.0, 100.0)


def gamma_for_objective(method: str, gamma_bc_label: float, shift_signed_vg: bool) -> float:
    if method == VG_SIGNED and bool(shift_signed_vg):
        return float(gamma_bc_label) + math.log(2.0)
    return float(gamma_bc_label)
