#!/usr/bin/env python3
"""
Self-contained Variational Garrote sparse-regression trainer.

This script trains the VG smooth-mask sparse-regression model with:
  1. one fixed gamma value,
  2. one selected repeat from a prepared .npz dataset,
  3. optional minibatch training,
  4. inner k-fold CV to choose training step,
  5. final refit on the full outer training set,
  6. final evaluation on the outer test set.

Expected input .npz format:
  X      : shape (R, n_train, p)
  y      : shape (R, n_train)
  Xtest  : shape (R, n_test, p)
  ytest  : shape (R, n_test)

VG latent variable:
  s_i in {0, 1}
  Q_i(s_i=1) = m_i
  Q_i(s_i=0) = 1 - m_i
  m_i = sigmoid(a_i)

Effective coefficient:
  beta_eff_i = w_i * m_i

Expected squared error:
  E_Q ||y - X (w * s)||^2
    = ||y - X (w * m)||^2
      + sum_i ||X_i||^2 w_i^2 m_i (1 - m_i)

Profiled-noise VG free energy:
  F = 0.5 * M * log(rss + varcorr + eps)
      + gamma * sum_i m_i
      + sum_i [m_i log m_i + (1-m_i) log(1-m_i)]

This version is intentionally organized parallel to train_bc.py.
Shared training protocol:
  AdamW, cosine learning-rate decay, float32 tensors, full-batch default,
  hard-pruned CV validation selection.

Essential VG-specific difference:
  w is a signed real coefficient. By default, w ~ N(0,1), matching the
  manuscript-style VG weight initialization. The mask logit a defaults to
  U(-0.2,0.2), so m starts near 0.5 for practical optimization stability.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch


# ======================================================================================
# Basic metrics
# ======================================================================================

def relerr_np(y, pred):
    """Relative L2 prediction error."""
    return float(np.sqrt(np.sum((y - pred) ** 2) / (np.sum(y ** 2) + 1e-30)))


# ======================================================================================
# Initialization
# ======================================================================================

def init_vector(p_dim, device, kind, value=0.0, noise=0.0):
    """
    Flexible initializer for one VG parameter vector.

    kind:
      normal  : value * N(0,1). For VG w, value=1 gives manuscript-style N(0,1).
      u       : Uniform(-value, value). Example value=0.2 gives U(-0.2,0.2).
      zero    : all zeros.
      const   : all entries equal to value.
      pol     : polarized +/- value, plus optional Gaussian noise.

    For VG:
      w kind="normal", value=1.0 -> w ~ N(0,1), signed real coefficients.
      a kind="u", value=0.2      -> m=sigmoid(a) starts near 0.5.
      a kind="const", value=20   -> m starts near 1, close to original VG manuscript.
    """
    kind = str(kind).lower()

    if kind == "normal":
        x = float(value) * torch.randn(p_dim, device=device)

    elif kind == "u":
        x = -float(value) + 2.0 * float(value) * torch.rand(p_dim, device=device)

    elif kind == "zero":
        x = torch.zeros(p_dim, device=device)

    elif kind == "const":
        x = torch.full((p_dim,), float(value), device=device)

    elif kind == "pol":
        signs = torch.where(
            torch.rand(p_dim, device=device) < 0.5,
            torch.full((p_dim,), -1.0, device=device),
            torch.full((p_dim,),  1.0, device=device),
        )
        x = float(value) * signs + float(noise) * torch.randn(p_dim, device=device)

    else:
        raise ValueError(f"Unknown init kind: {kind}. Use normal, u, zero, const, or pol.")

    if kind != "pol" and float(noise) != 0.0:
        x = x + float(noise) * torch.randn(p_dim, device=device)

    return torch.nn.Parameter(x)


def make_init(p_dim, device, args):
    """
    Initialize VG trainable variables w and a.

    w is the signed real regression coefficient.
    a controls m = sigmoid(a), the active probability.
    """
    w = init_vector(
        p_dim, device,
        kind=args.init_b,
        value=args.init_b_value,
        noise=args.init_b_noise,
    )

    a = init_vector(
        p_dim, device,
        kind=args.init_a,
        value=args.init_a_value,
        noise=args.init_a_noise,
    )

    return w, a


# ======================================================================================
# Core Variational Garrote free energy
# ======================================================================================

def vg_loss(X, y, w, a, gamma, eps=1e-12):
    """
    VG profiled-noise variational free energy.

    Variables:
      a -> m = sigmoid(a), probability that feature is active
      w -> signed regression coefficient

    Effective coefficient:
      beta_eff_i = w_i * m_i

    Variance correction:
      Var[s_i] = m_i(1-m_i)
    """
    m = torch.sigmoid(a)                                      # active probability
    eff = w * m                                               # effective regression coefficient

    r = y - X @ eff                                           # residual using mean selector
    rss = torch.sum(r * r)                                    # squared residual sum

    var_s = m * (1.0 - m)                                     # selector variance
    x2_sum = torch.sum(X * X, dim=0)                          # sum_mu X_{mu,i}^2
    varcorr = torch.sum(var_s * w * w * x2_sum)               # VG variance correction

    eps_t = torch.as_tensor(eps, dtype=X.dtype, device=X.device)
    neg_entropy = torch.sum(                                  # E_Q[log Q]
        m * torch.log(m + eps_t)
        + (1.0 - m) * torch.log(1.0 - m + eps_t)
    )

    gamma_t = torch.as_tensor(gamma, dtype=X.dtype, device=X.device)
    prior = gamma_t * torch.sum(m)                            # sparsity prior term

    loss = 0.5 * X.shape[0] * torch.log(rss + varcorr + eps_t) + neg_entropy + prior

    return loss, m, w, eff


# ======================================================================================
# Optional diagnostics
# ======================================================================================

def vg_diagnostic_metrics_np(X, y, m, w, gamma, eps=1e-12, tag="final_refit"):
    """
    Final-state diagnostic summary from saved numpy arrays.
    Used after refit. Does not affect training.
    """
    eff = w * m
    r = y - X @ eff
    rss = float(np.sum(r * r))

    var_s = m * (1.0 - m)
    x2_sum = np.sum(X * X, axis=0)
    varcorr = float(np.sum(var_s * w * w * x2_sum))

    neg_entropy = float(np.sum(m * np.log(m + eps) + (1.0 - m) * np.log(1.0 - m + eps)))
    entropy = -neg_entropy
    prior = float(gamma * np.sum(m))

    fit_total = rss + varcorr + eps
    logdata = float(0.5 * X.shape[0] * np.log(fit_total))
    loss = logdata + neg_entropy + prior

    abs_eff = np.abs(eff)

    return {
        "tag": str(tag),
        "step": -1,
        "err": float(relerr_np(y, X @ eff)),

        "loss": loss,
        "logdata": logdata,
        "rss": rss,
        "varcorr": varcorr,
        "fit_total": fit_total,
        "log_fit_total": float(np.log(fit_total)),

        "neg_entropy": neg_entropy,
        "entropy": entropy,
        "penalty": prior,

        "sum_m": float(np.sum(m)),
        "mean_m": float(np.mean(m)),
        "median_m": float(np.median(m)),
        "max_m": float(np.max(m)),
        "min_m": float(np.min(m)),

        "n_eff_sum_m": float(np.sum(m)),

        "abs_eff_median": float(np.median(abs_eff)),
        "abs_eff_q90": float(np.quantile(abs_eff, 0.90)),
        "abs_eff_q99": float(np.quantile(abs_eff, 0.99)),
        "abs_eff_max": float(np.max(abs_eff)),

        "w_median": float(np.median(w)),
        "w_q90": float(np.quantile(w, 0.90)),
        "w_q99": float(np.quantile(w, 0.99)),
        "w_max": float(np.max(w)),
        "w_min": float(np.min(w)),
    }


def write_diagnostic_csv(path, rows):
    """Write a list of diagnostic dicts to CSV."""
    if not rows:
        return

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    keys = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


# ======================================================================================
# Minibatch helper
# ======================================================================================

def new_epoch_state(n, device):
    """Create a shuffled minibatch epoch state."""
    return {"perm": torch.randperm(n, device=device), "pos": 0, "n": n}


def minibatch_or_fullbatch(X, y, batch_size, drop_tail_below=0, state=None):
    """
    Return one minibatch without replacement.

    If batch_size <= 0 or batch_size >= n, this becomes full-batch training.
    """
    n = X.shape[0]

    if batch_size is None or int(batch_size) <= 0 or int(batch_size) >= n:
        return X, y

    bs = min(int(batch_size), n)
    drop_tail_below = int(drop_tail_below or 0)

    if state is None:
        state = {}

    need_new_epoch = (
        "perm" not in state
        or "pos" not in state
        or state.get("n") != n
        or state["perm"].device != X.device
    )

    if need_new_epoch:
        state.clear()
        state.update(new_epoch_state(n, X.device))

    while True:
        pos = int(state["pos"])

        if pos >= n:
            state.clear()
            state.update(new_epoch_state(n, X.device))
            pos = 0

        end = min(pos + bs, n)
        tail_size = end - pos
        is_tail = end == n and tail_size < bs

        if is_tail and tail_size <= drop_tail_below:
            state.clear()
            state.update(new_epoch_state(n, X.device))
            continue

        state["pos"] = end
        idx = state["perm"][pos:end]
        return X[idx], y[idx]


# ======================================================================================
# Evaluation
# ======================================================================================

def evaluate_state(X_loss_t, y_loss_t, X_eval_np, y_eval_np, w, a, args):
    """
    Evaluate current state.

    The loss is computed on X_loss_t/y_loss_t.
    The prediction error is computed on X_eval_np/y_eval_np.
    """
    with torch.no_grad():
        loss, m, w_eff, eff = vg_loss(
            X_loss_t, y_loss_t, w, a,
            args.gamma, args.eps,
        )

        eff_np = eff.detach().cpu().numpy()
        m_np = m.detach().cpu().numpy()
        w_np = w_eff.detach().cpu().numpy()

        err = relerr_np(y_eval_np, X_eval_np @ eff_np)
        rho_m = float(np.mean(m_np))
        n_eff = float(np.sum(m_np))

        # Hard-pruned validation metric:
        # keep top round(n_eff) coefficients by |beta_eff|, then evaluate prediction error.
        hardK = int(max(1, min(round(float(n_eff)), eff_np.shape[0])))
        hard_eff_np = np.zeros_like(eff_np)
        hard_idx = np.argsort(-np.abs(eff_np))[:hardK]
        hard_eff_np[hard_idx] = eff_np[hard_idx]
        hard_err = relerr_np(y_eval_np, X_eval_np @ hard_eff_np)

    return {
        "loss": float(loss.detach().cpu()),
        "err": float(err),
        "hard_err": float(hard_err),
        "hardK": int(hardK),
        "rho_m": rho_m,
        "n_eff": n_eff,
        "eff": eff_np,
        "m": m_np,
        "w": w_np,
    }


# ======================================================================================
# Training one split
# ======================================================================================

def train_curve(Xtr_np, ytr_np, Xval_np, yval_np, args, seed):
    """
    Train on one CV training fold and record validation error over time.
    """
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available() and args.device == "cuda":
        torch.cuda.manual_seed_all(seed)

    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")

    Xtr = torch.tensor(Xtr_np, dtype=torch.float32, device=device)
    ytr = torch.tensor(ytr_np, dtype=torch.float32, device=device)

    p_dim = Xtr_np.shape[1]
    w, a = make_init(p_dim, device, args)

    opt = torch.optim.AdamW([w, a], lr=args.lr, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.steps, eta_min=args.lr_final
    )

    mb_state = {}
    steps, val_errs, hard_val_errs, hardKs, n_effs, train_losses = [], [], [], [], [], []
    diagnostic_rows = []

    for step in range(args.steps):
        Xb, yb = minibatch_or_fullbatch(
            Xtr, ytr, args.batch_size,
            drop_tail_below=args.drop_tail_below,
            state=mb_state,
        )

        opt.zero_grad(set_to_none=True)
        loss, m, w_state, eff = vg_loss(
            Xb, yb, w, a,
            args.gamma, args.eps,
        )
        loss.backward()
        opt.step()
        scheduler.step()

        with torch.no_grad():
            a.clamp_(-20, 20)
            w.clamp_(-30, 30)

        if step % args.eval_every == 0 or step == args.steps - 1:
            E = evaluate_state(Xtr, ytr, Xval_np, yval_np, w, a, args)
            steps.append(step)
            val_errs.append(E["err"])
            hard_val_errs.append(E["hard_err"])
            hardKs.append(E["hardK"])
            n_effs.append(E["n_eff"])
            train_losses.append(E["loss"])

    return {
        "steps": np.asarray(steps, dtype=np.int64),
        "val_errs": np.asarray(val_errs, dtype=np.float64),
        "hard_val_errs": np.asarray(hard_val_errs, dtype=np.float64),
        "hardKs": np.asarray(hardKs, dtype=np.float64),
        "n_effs": np.asarray(n_effs, dtype=np.float64),
        "train_losses": np.asarray(train_losses, dtype=np.float64),
        "diagnostic_rows": diagnostic_rows,
    }


def refit_to_step(Xtrain_np, ytrain_np, Xtest_np, ytest_np, args, seed, selected_step):
    """
    Refit on the full outer training set up to selected_step, then evaluate outer test.
    """
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available() and args.device == "cuda":
        torch.cuda.manual_seed_all(seed)

    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")

    Xtrain = torch.tensor(Xtrain_np, dtype=torch.float32, device=device)
    ytrain = torch.tensor(ytrain_np, dtype=torch.float32, device=device)

    p_dim = Xtrain_np.shape[1]
    w, a = make_init(p_dim, device, args)

    opt = torch.optim.AdamW([w, a], lr=args.lr, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.steps, eta_min=args.lr_final
    )

    mb_state = {}

    for step in range(selected_step + 1):
        Xb, yb = minibatch_or_fullbatch(
            Xtrain, ytrain, args.batch_size,
            drop_tail_below=args.drop_tail_below,
            state=mb_state,
        )

        opt.zero_grad(set_to_none=True)
        loss, m, w_state, eff = vg_loss(
            Xb, yb, w, a,
            args.gamma, args.eps,
        )
        loss.backward()
        opt.step()
        scheduler.step()

        with torch.no_grad():
            a.clamp_(-20, 20)
            w.clamp_(-30, 30)

    train_E = evaluate_state(Xtrain, ytrain, Xtrain_np, ytrain_np, w, a, args)
    test_E = evaluate_state(Xtrain, ytrain, Xtest_np, ytest_np, w, a, args)

    return {
        "selected_step": int(selected_step),
        "train_loss": train_E["loss"],

        # Soft beta_eff errors, parallel to train_bc.py's refit train_err/test_err.
        "train_err": train_E["err"],
        "test_err": test_E["err"],

        # Hard-pruned errors, included explicitly for final sparse-curve plotting.
        "hard_train_err": train_E["hard_err"],
        "hard_test_err": test_E["hard_err"],
        "hardK": train_E["hardK"],

        "rho_m": train_E["rho_m"],
        "n_eff": train_E["n_eff"],
        "eff": train_E["eff"].astype(np.float32),
        "m": train_E["m"].astype(np.float32),
        "w": train_E["w"].astype(np.float32),
    }


# ======================================================================================
# Main
# ======================================================================================

def parse_args():
    ap = argparse.ArgumentParser()

    ap.add_argument("--data-npz", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--repeat-index", type=int, required=True)
    ap.add_argument("--init-repeat", type=int, default=0)

    ap.add_argument("--gamma", type=float, default=3.0)

    # VG uses two trainable variables:
    #   b argument controls the signed coefficient w directly.
    #   a argument controls m = sigmoid(a).
    #
    # Defaults:
    #   w ~ N(0,1), manuscript-style VG signed coefficient initialization.
    #   a ~ U(-0.2,0.2), so m starts near 0.5 for practical stability.
    ap.add_argument("--init-b", default="normal", choices=["normal", "u", "zero", "const", "pol"])
    ap.add_argument("--init-b-value", type=float, default=1.0)
    ap.add_argument("--init-b-noise", type=float, default=0.0)

    ap.add_argument("--init-a", default="u", choices=["normal", "u", "zero", "const", "pol"])
    ap.add_argument("--init-a-value", type=float, default=0.2)
    ap.add_argument("--init-a-noise", type=float, default=0.0)

    # Accepted for command-line compatibility with BC scripts, but unused in VG.
    ap.add_argument("--init-c", default="u", choices=["normal", "u", "zero", "const", "pol"])
    ap.add_argument("--init-c-value", type=float, default=0.2)
    ap.add_argument("--init-c-noise", type=float, default=0.0)

    ap.add_argument("--kfold", type=int, default=5)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--lr-final", type=float, default=1e-5)
    ap.add_argument("--eval-every", type=int, default=50)

    ap.add_argument("--batch-size", type=int, default=999999)
    ap.add_argument("--drop-tail-below", type=int, default=2)

    ap.add_argument("--eps", type=float, default=1e-12)

    ap.add_argument("--base-seed", type=int, default=260514)
    ap.add_argument("--device", default="cpu")

    # Accepted for interface compatibility. No VG diagnostics are currently saved by default.
    ap.add_argument("--save-diagnostics", action="store_true")
    ap.add_argument("--diagnostic-print", action="store_true")
    ap.add_argument("--diagnostic-every", type=int, default=0)

    ap.add_argument(
        "--select-metric",
        default="hardval",
        choices=["softval", "hardval"],
        help="Checkpoint selection metric. softval uses full beta_eff CV validation error. hardval uses top round(n_eff) hard-pruned CV validation error.",
    )

    return ap.parse_args()


def main():
    args = parse_args()
    if args.kfold < 2:
        raise ValueError("--kfold must be at least 2 for inner CV.")

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    outfile = outdir / (
        f"vg_cvrefit_repeat{args.repeat_index:03d}"
        f"_init{args.init_repeat:03d}"
        f"_gamma{args.gamma:g}"
        f"_b{args.init_b}{args.init_b_value:g}n{args.init_b_noise:g}"
        f"_a{args.init_a}{args.init_a_value:g}n{args.init_a_noise:g}.npz"
    )

    if outfile.exists() and outfile.stat().st_size > 0:
        print("SKIP existing:", outfile, flush=True)
        return

    D = np.load(args.data_npz, allow_pickle=True)

    Xouter = D["X"][args.repeat_index].astype(np.float32)
    youter = D["y"][args.repeat_index].astype(np.float32)
    Xtest = D["Xtest"][args.repeat_index].astype(np.float32)
    ytest = D["ytest"][args.repeat_index].astype(np.float32)

    n, p_dim = Xouter.shape

    seed_raw = args.base_seed + 100000 * args.init_repeat + args.repeat_index
    seed = int(seed_raw % (2**32 - 1))

    print("=" * 100, flush=True)
    print("VG CV-refit training", flush=True)
    print("data:", args.data_npz, flush=True)
    print("repeat_index:", args.repeat_index, "init_repeat:", args.init_repeat, flush=True)
    print("outer train:", Xouter.shape, "outer test:", Xtest.shape, flush=True)
    print("gamma:", args.gamma, flush=True)
    print(
        "init:",
        f"b={args.init_b}{args.init_b_value:g},noise={args.init_b_noise:g}",
        f"a={args.init_a}{args.init_a_value:g},noise={args.init_a_noise:g}",
        flush=True,
    )
    print("VG model: signed w, m=sigmoid(a), beta_eff=w*m", flush=True)
    print("free energy: 0.5*M*log(rss+varcorr+eps) + entropy_kl + gamma*sum(m)", flush=True)
    print("kfold:", args.kfold, "steps:", args.steps, "eval_every:", args.eval_every, flush=True)
    print("batch_size:", args.batch_size, "drop_tail_below:", args.drop_tail_below, flush=True)
    print(
        "lr:", args.lr,
        "lr_final:", args.lr_final,
        "optimizer: AdamW",
        "schedule: CosineAnnealingLR",
        "seed:", seed,
        "seed_raw:", seed_raw,
        flush=True,
    )
    print("select_metric:", args.select_metric, flush=True)
    print("=" * 100, flush=True)

    rng = np.random.default_rng(seed + 999)
    perm = rng.permutation(n)
    folds = np.array_split(perm, args.kfold)

    fold_curves = []
    common_steps = None
    all_cv_diagnostic_rows = []

    for k, val_idx in enumerate(folds):
        train_idx = np.setdiff1d(np.arange(n), val_idx, assume_unique=False)

        print("-" * 100, flush=True)
        print(f"CV fold {k + 1}/{args.kfold}: train={len(train_idx)} val={len(val_idx)}", flush=True)

        curve = train_curve(
            Xouter[train_idx], youter[train_idx],
            Xouter[val_idx], youter[val_idx],
            args,
            seed=seed + 1000 * k,
        )

        fold_curves.append(curve)

        if common_steps is None:
            common_steps = curve["steps"]
        else:
            assert np.array_equal(common_steps, curve["steps"])

        best_j = int(np.argmin(curve["hard_val_errs"] if args.select_metric == "hardval" else curve["val_errs"]))
        print(
            f"fold {k}: best_step={curve['steps'][best_j]} "
            f"best_val={curve['val_errs'][best_j]:.6g} "
            f"best_hardval={curve['hard_val_errs'][best_j]:.6g} "
            f"n_eff={curve['n_effs'][best_j]:.6g} "
            f"hardK={curve['hardKs'][best_j]:.6g}",
            flush=True,
        )

    val_mat = np.vstack([c["val_errs"] for c in fold_curves])
    hard_val_mat = np.vstack([c["hard_val_errs"] for c in fold_curves])
    hardK_mat = np.vstack([c["hardKs"] for c in fold_curves])
    neff_mat = np.vstack([c["n_effs"] for c in fold_curves])
    loss_mat = np.vstack([c["train_losses"] for c in fold_curves])

    mean_cv_val = val_mat.mean(axis=0)
    std_cv_val = val_mat.std(axis=0, ddof=1) if args.kfold > 1 else np.zeros_like(mean_cv_val)
    mean_cv_hardval = hard_val_mat.mean(axis=0)
    std_cv_hardval = hard_val_mat.std(axis=0, ddof=1) if args.kfold > 1 else np.zeros_like(mean_cv_hardval)
    mean_cv_hardK = hardK_mat.mean(axis=0)
    std_cv_hardK = hardK_mat.std(axis=0, ddof=1) if args.kfold > 1 else np.zeros_like(mean_cv_hardK)
    mean_cv_neff = neff_mat.mean(axis=0)
    std_cv_neff = neff_mat.std(axis=0, ddof=1) if args.kfold > 1 else np.zeros_like(mean_cv_neff)

    if args.select_metric == "hardval":
        best_j = int(np.argmin(mean_cv_hardval))
    else:
        best_j = int(np.argmin(mean_cv_val))
    selected_step = int(common_steps[best_j])

    print("=" * 100, flush=True)
    print(
        f"CV selected_step={selected_step} "
        f"select_metric={args.select_metric} "
        f"mean_cv_val={mean_cv_val[best_j]:.6g} "
        f"mean_cv_hardval={mean_cv_hardval[best_j]:.6g} "
        f"mean_cv_neff={mean_cv_neff[best_j]:.6g} "
        f"mean_cv_hardK={mean_cv_hardK[best_j]:.6g}",
        flush=True,
    )
    print("Refit on full outer training set and evaluate outer test...", flush=True)

    refit = refit_to_step(
        Xouter, youter,
        Xtest, ytest,
        args,
        seed=seed,
        selected_step=selected_step,
    )

    print(
        f"REFIT selected_step={selected_step} "
        f"train_err={refit['train_err']:.6g} "
        f"test_err={refit['test_err']:.6g} "
        f"hard_train_err={refit['hard_train_err']:.6g} "
        f"hard_test_err={refit['hard_test_err']:.6g} "
        f"n_eff={refit['n_eff']:.6g} "
        f"hardK={refit['hardK']}",
        flush=True,
    )

    hardK = int(max(1, min(round(float(refit["n_eff"])), refit["eff"].shape[0])))
    beta_hard = np.zeros_like(refit["eff"], dtype=np.float32)
    hard_idx = np.argsort(-np.abs(refit["eff"]))[:hardK]
    beta_hard[hard_idx] = refit["eff"][hard_idx]

    np.savez_compressed(
        outfile,
        method="VG_cvrefit",
        model_core=np.array("VG signed-w smooth-mask core"),
        data_npz=args.data_npz,
        repeat_index=args.repeat_index,
        init_repeat=args.init_repeat,
        seed=seed,
        seed_raw=seed_raw,
        gamma=args.gamma,
        init_b=np.array(args.init_b),
        init_b_value=args.init_b_value,
        init_b_noise=args.init_b_noise,
        init_a=np.array(args.init_a),
        init_a_value=args.init_a_value,
        init_a_noise=args.init_a_noise,
        kfold=args.kfold,
        steps=args.steps,
        lr=args.lr,
        lr_final=args.lr_final,
        optimizer=np.array("AdamW_weight_decay0"),
        lr_schedule=np.array("CosineAnnealingLR"),
        eval_every=args.eval_every,
        batch_size=args.batch_size,
        drop_tail_below=args.drop_tail_below,
        eps=args.eps,
        outer_train_n=n,
        outer_test_n=Xtest.shape[0],
        p_dim=p_dim,
        cv_steps=common_steps,
        cv_val_errs=val_mat,
        cv_hard_val_errs=hard_val_mat,
        cv_hardKs=hardK_mat,
        cv_n_effs=neff_mat,
        cv_train_losses=loss_mat,
        mean_cv_val=mean_cv_val,
        std_cv_val=std_cv_val,
        mean_cv_hardval=mean_cv_hardval,
        std_cv_hardval=std_cv_hardval,
        mean_cv_hardK=mean_cv_hardK,
        std_cv_hardK=std_cv_hardK,
        mean_cv_neff=mean_cv_neff,
        std_cv_neff=std_cv_neff,
        select_metric=np.array(args.select_metric),
        selected_step=selected_step,
        selected_cv_val=float(mean_cv_val[best_j]),
        selected_cv_hardval=float(mean_cv_hardval[best_j]),
        selected_cv_neff=float(mean_cv_neff[best_j]),
        selected_cv_hardK=float(mean_cv_hardK[best_j]),

        # Soft beta_eff metrics, parallel to train_bc.py.
        refit_train_loss=refit["train_loss"],
        refit_train_err=refit["train_err"],
        refit_test_err=refit["test_err"],

        # Hard-pruned sparse metrics.
        hard_train_err=refit["hard_train_err"],
        hard_test_err=refit["hard_test_err"],
        refit_hard_train_err=refit["hard_train_err"],
        refit_hard_test_err=refit["hard_test_err"],
        refit_hardK=hardK,

        refit_rho_m=refit["rho_m"],
        refit_n_eff=refit["n_eff"],
        refit_rho_eff=refit["rho_m"],

        eff=refit["eff"],
        selected_beta=beta_hard,
        beta_hard=beta_hard,
        hard_idx=hard_idx.astype(np.int64),
        m=refit["m"],
        w=refit["w"],

        vg_w_init_interpretation=np.array("w is signed real coefficient; default w ~ N(0,1), manuscript-style"),
        objective=np.array("0.5*M*log(rss + varcorr + eps) + gamma*sum(m) + sum(m log m + (1-m) log(1-m))"),
    )

    if args.save_diagnostics:
        final_diag = vg_diagnostic_metrics_np(
            Xouter, youter,
            refit["m"], refit["w"],
            gamma=args.gamma,
            eps=args.eps,
            tag="final_refit_outer_train",
        )
        final_diag["repeat_index"] = int(args.repeat_index)
        final_diag["init_repeat"] = int(args.init_repeat)
        final_diag["gamma"] = float(args.gamma)
        final_diag["selected_step"] = int(selected_step)
        final_diag["outer_test_err"] = float(refit["test_err"])
        final_diag["outer_train_err"] = float(refit["train_err"])
        final_diag["outer_hard_test_err"] = float(refit["hard_test_err"])
        final_diag["outer_hard_train_err"] = float(refit["hard_train_err"])
        final_diag["refit_n_eff"] = float(refit["n_eff"])
        final_diag["refit_hardK"] = int(hardK)

        final_diag_file = outfile.with_suffix(".final_diagnostics.csv")
        write_diagnostic_csv(final_diag_file, [final_diag])
        print("saved diagnostics:", final_diag_file, flush=True)

    print("saved:", outfile, flush=True)


if __name__ == "__main__":
    main()
