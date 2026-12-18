#!/usr/bin/env python3
"""
Self-contained Blume--Capel variational sparse-regression trainer.

This script trains the BC smooth-floor sparse-regression model with:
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

Example:
python -u train_bc_260522.py \
  --data-npz spectroscopy_gasoline_260512/npz/gasoline_NIR_octane_R30.npz \
  --outdir results_bc_gasoline \
  --repeat-index 0 \
  --init-repeat 0 \
  --gamma 3 \
  --init-b u --init-b-value 0.2 \
  --init-a u --init-a-value 0.2 \
  --init-c pol --init-c-value 2.0 --init-c-noise 0.2 \
  --kfold 5 \
  --steps 4000 \
  --eval-every 100 \
  --batch-size 16 \
  --device cuda
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


# ======================================================================================
# Basic metrics
# ======================================================================================

def relerr_np(y, pred):
    """Relative L2 prediction error."""
    return float(np.sqrt(np.sum((y - pred) ** 2) / (np.sum(y ** 2) + 1e-30)))


# ======================================================================================
# Initialization
# ======================================================================================

def init_vector(p_dim, device, kind, value=0.0, noise=0.2):
    """
    Flexible initializer for one BC parameter vector.

    kind:
      u       : Uniform(-value, value). Example value=0.2 gives U(-0.2,0.2).
      zero    : all zeros.
      const   : all entries equal to value.
      pol     : polarized +/- value, plus optional Gaussian noise.

    Examples:
      kind="u",    value=0.2  -> U(-0.2, 0.2)
      kind="zero", value=0.0  -> 0
      kind="const",value=6.9  -> 6.9
      kind="pol",  value=2.0  -> +/-2.0 + noise*N(0,1)

    For c:
      c kind="pol", value=1.75 is the old style cpm1.75.
      c kind="u",   value=0.2  gives c near zero and p near 1/2.

    For a:
      a kind="u",     value=0.2 gives m near 1/2.
      a kind="const", value=6.9 gives m near 0.999.
      a kind="pol",   value=6.9 gives mixed m near 0 and near 1.
    """
    kind = str(kind).lower()

    if kind == "u":
        x = -float(value) + 2.0 * float(value) * torch.rand(p_dim, device=device)  # U(-value,value)

    elif kind == "zero":
        x = torch.zeros(p_dim, device=device)                                      # all zero

    elif kind == "const":
        x = torch.full((p_dim,), float(value), device=device)                      # all value

    elif kind == "pol":
        signs = torch.where(                                                       # random +/- signs
            torch.rand(p_dim, device=device) < 0.5,
            torch.full((p_dim,), -1.0, device=device),
            torch.full((p_dim,),  1.0, device=device),
        )
        x = float(value) * signs + float(noise) * torch.randn(p_dim, device=device) # +/-value + noise

    else:
        raise ValueError(f"Unknown init kind: {kind}. Use u, zero, const, or pol.")

    return torch.nn.Parameter(x)


def make_init(p_dim, device, args):
    """
    Initialize BC trainable variables b, a, c.

    b controls positive coefficient magnitude w through smooth-floor softplus.
    a controls m = sigmoid(a), the active probability.
    c controls p = sigmoid(c), the positive-sign probability.
    """
    b = init_vector(                                                               # initialize b
        p_dim, device,
        kind=args.init_b,
        value=args.init_b_value,
        noise=args.init_b_noise,
    )

    a = init_vector(                                                               # initialize a
        p_dim, device,
        kind=args.init_a,
        value=args.init_a_value,
        noise=args.init_a_noise,
    )

    c = init_vector(                                                               # initialize c
        p_dim, device,
        kind=args.init_c,
        value=args.init_c_value,
        noise=args.init_c_noise,
    )

    return b, a, c



# ======================================================================================
# Core Blume--Capel variational free energy
# ======================================================================================

def bc_loss(X, y, b, a, c, gamma, delta=0.0, w_floor=0.01, w_floor_tau=1e-3):
    """
    BC smooth-floor variational free energy.

    Variables:
      a -> m = sigmoid(a), probability that feature is active
      c -> p = sigmoid(c), conditional probability of positive active state
      q = 2p - 1, conditional active-state mean sign
      b -> positive coefficient magnitude w

    Effective coefficient:
      beta_eff_i = w_i * m_i * (2p_i - 1)

    Variance correction:
      Var[s_i] = E[s_i^2] - E[s_i]^2
               = m_i - (m_i * (2p_i - 1))^2
    """
    m = torch.sigmoid(a)                                      # active probability
    p = torch.sigmoid(c)                                      # positive-state probability
    q = 2.0 * p - 1.0                                        # conditional signed mean

    w_raw = F.softplus(b)                                     # positive raw magnitude
    w = float(w_floor) + float(w_floor_tau) * F.softplus(     # smooth lower floor for w
        (w_raw - float(w_floor)) / float(w_floor_tau)
    )

    eff = w * m * q                                           # effective regression coefficient
    r = y - X @ eff                                           # residual using mean selector
    rss = torch.sum(r * r)                                    # squared residual sum

    var_s = m - (m * q) ** 2                                  # selector variance
    x2_sum = torch.sum(X * X, dim=0)                          # sum_mu X_{mu,i}^2
    varcorr = torch.sum(var_s * w * w * x2_sum)               # VG/BC variance correction

    eps = 1e-12                                               # log safety
    neg_entropy_m = torch.sum(                                # mean-field binary entropy part
        m * torch.log(m + eps)
        + (1.0 - m) * torch.log(1.0 - m + eps)
    )
    neg_entropy_p = torch.sum(                                # conditional sign entropy part
        m * (
            p * torch.log(p + eps)
            + (1.0 - p) * torch.log(1.0 - p + eps)
        )
    )
    neg_entropy = neg_entropy_m + neg_entropy_p               # E_Q[log Q]

    delta_t = torch.as_tensor(delta, dtype=X.dtype, device=X.device)       # field parameter
    gamma_t = torch.as_tensor(gamma, dtype=X.dtype, device=X.device)       # sparsity parameter

    prior = (gamma_t + torch.log(2.0 * torch.cosh(delta_t))) * torch.sum(m) # BC prior term
    prior = prior + delta_t * torch.sum(m * q)                              # signed-field term

    loss = 0.5 * X.shape[0] * torch.log(rss + varcorr + eps) + neg_entropy + prior

    return loss, m, p, w, eff




# ======================================================================================
# Optional diagnostics
# ======================================================================================

def bc_diagnostic_metrics_torch(X, y, b, a, c, args, step=None, err=None, tag=""):
    """
    Diagnostic summary for current BC state.

    This function only reads the current state. It does not change training.
    It is called only when --save-diagnostics is used.
    """
    with torch.no_grad():
        m = torch.sigmoid(a)
        p = torch.sigmoid(c)
        q = 2.0 * p - 1.0

        w_raw = F.softplus(b)
        w = float(args.w_floor) + float(args.w_floor_tau) * F.softplus(
            (w_raw - float(args.w_floor)) / float(args.w_floor_tau)
        )

        eff = w * m * q
        r = y - X @ eff
        rss = torch.sum(r * r)

        var_s = m - (m * q) ** 2
        x2_sum = torch.sum(X * X, dim=0)
        varcorr = torch.sum(var_s * w * w * x2_sum)

        eps = 1e-12
        neg_entropy_m = torch.sum(
            m * torch.log(m + eps)
            + (1.0 - m) * torch.log(1.0 - m + eps)
        )
        neg_entropy_p = torch.sum(
            m * (
                p * torch.log(p + eps)
                + (1.0 - p) * torch.log(1.0 - p + eps)
            )
        )
        neg_entropy = neg_entropy_m + neg_entropy_p
        entropy = -neg_entropy

        delta_t = torch.as_tensor(args.delta, dtype=X.dtype, device=X.device)
        gamma_t = torch.as_tensor(args.gamma, dtype=X.dtype, device=X.device)

        prior = (gamma_t + torch.log(2.0 * torch.cosh(delta_t))) * torch.sum(m)
        prior = prior + delta_t * torch.sum(m * q)

        fit_total = rss + varcorr + eps
        logdata = 0.5 * X.shape[0] * torch.log(fit_total)
        loss = logdata + neg_entropy + prior

        abs_eff = torch.abs(eff)
        softK_wfloor = torch.sum(abs_eff / (abs_eff + float(args.w_floor)))
        hardK_wfloor = torch.sum(abs_eff > float(args.w_floor))
        n_eff_rho = torch.sum(torch.abs(m * q))

        row = {
            "tag": str(tag),
            "step": int(step) if step is not None else -1,
            "err": float(err) if err is not None else float("nan"),

            "loss": float(loss.detach().cpu()),
            "logdata": float(logdata.detach().cpu()),
            "rss": float(rss.detach().cpu()),
            "varcorr": float(varcorr.detach().cpu()),
            "fit_total": float(fit_total.detach().cpu()),
            "log_fit_total": float(torch.log(fit_total).detach().cpu()),

            "neg_entropy": float(neg_entropy.detach().cpu()),
            "neg_entropy_m": float(neg_entropy_m.detach().cpu()),
            "neg_entropy_p": float(neg_entropy_p.detach().cpu()),
            "entropy": float(entropy.detach().cpu()),
            "penalty": float(prior.detach().cpu()),

            "sum_m": float(torch.sum(m).detach().cpu()),
            "mean_m": float(torch.mean(m).detach().cpu()),
            "median_m": float(torch.median(m).detach().cpu()),
            "max_m": float(torch.max(m).detach().cpu()),
            "min_m": float(torch.min(m).detach().cpu()),

            "mean_p": float(torch.mean(p).detach().cpu()),
            "median_p": float(torch.median(p).detach().cpu()),
            "max_p": float(torch.max(p).detach().cpu()),
            "min_p": float(torch.min(p).detach().cpu()),
            "median_abs_q": float(torch.median(torch.abs(q)).detach().cpu()),
            "max_abs_q": float(torch.max(torch.abs(q)).detach().cpu()),

            "n_eff_rho_abs_mq": float(n_eff_rho.detach().cpu()),
            "softK_wfloor": float(softK_wfloor.detach().cpu()),
            "hardK_wfloor": int(hardK_wfloor.detach().cpu()),

            "abs_eff_median": float(torch.median(abs_eff).detach().cpu()),
            "abs_eff_q90": float(torch.quantile(abs_eff, 0.90).detach().cpu()),
            "abs_eff_q99": float(torch.quantile(abs_eff, 0.99).detach().cpu()),
            "abs_eff_max": float(torch.max(abs_eff).detach().cpu()),

            "w_median": float(torch.median(w).detach().cpu()),
            "w_q90": float(torch.quantile(w, 0.90).detach().cpu()),
            "w_q99": float(torch.quantile(w, 0.99).detach().cpu()),
            "w_max": float(torch.max(w).detach().cpu()),
        }

    return row


def bc_diagnostic_metrics_np(X, y, m, p, w, gamma, delta, w_floor, tag="final_refit"):
    """
    Final-state diagnostic summary from saved numpy arrays.
    Used after refit. Does not affect training.
    """
    q = 2.0 * p - 1.0
    eff = w * m * q
    r = y - X @ eff
    rss = float(np.sum(r * r))

    var_s = m - (m * q) ** 2
    x2_sum = np.sum(X * X, axis=0)
    varcorr = float(np.sum(var_s * w * w * x2_sum))

    eps = 1e-12
    neg_entropy_m = float(np.sum(m * np.log(m + eps) + (1.0 - m) * np.log(1.0 - m + eps)))
    neg_entropy_p = float(np.sum(m * (p * np.log(p + eps) + (1.0 - p) * np.log(1.0 - p + eps))))
    neg_entropy = neg_entropy_m + neg_entropy_p
    entropy = -neg_entropy

    prior = float((gamma + np.log(2.0 * np.cosh(delta))) * np.sum(m) + delta * np.sum(m * q))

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
        "neg_entropy_m": neg_entropy_m,
        "neg_entropy_p": neg_entropy_p,
        "entropy": entropy,
        "penalty": prior,

        "sum_m": float(np.sum(m)),
        "mean_m": float(np.mean(m)),
        "median_m": float(np.median(m)),
        "max_m": float(np.max(m)),
        "min_m": float(np.min(m)),

        "mean_p": float(np.mean(p)),
        "median_p": float(np.median(p)),
        "max_p": float(np.max(p)),
        "min_p": float(np.min(p)),
        "median_abs_q": float(np.median(np.abs(q))),
        "max_abs_q": float(np.max(np.abs(q))),

        "n_eff_rho_abs_mq": float(np.sum(np.abs(m * q))),
        "softK_wfloor": float(np.sum(abs_eff / (abs_eff + float(w_floor)))),
        "hardK_wfloor": int(np.sum(abs_eff > float(w_floor))),

        "abs_eff_median": float(np.median(abs_eff)),
        "abs_eff_q90": float(np.quantile(abs_eff, 0.90)),
        "abs_eff_q99": float(np.quantile(abs_eff, 0.99)),
        "abs_eff_max": float(np.max(abs_eff)),

        "w_median": float(np.median(w)),
        "w_q90": float(np.quantile(w, 0.90)),
        "w_q99": float(np.quantile(w, 0.99)),
        "w_max": float(np.max(w)),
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
        return X, y                                                  # full batch

    bs = min(int(batch_size), n)                                     # safe batch size
    drop_tail_below = int(drop_tail_below or 0)                       # tail-drop threshold

    if state is None:
        state = {}                                                   # mutable state holder

    need_new_epoch = (
        "perm" not in state
        or "pos" not in state
        or state.get("n") != n
        or state["perm"].device != X.device
    )

    if need_new_epoch:
        state.clear()
        state.update(new_epoch_state(n, X.device))                   # initialize epoch

    while True:
        pos = int(state["pos"])                                      # current epoch position

        if pos >= n:
            state.clear()
            state.update(new_epoch_state(n, X.device))               # reshuffle new epoch
            pos = 0

        end = min(pos + bs, n)                                       # proposed batch end
        tail_size = end - pos                                        # batch size this step
        is_tail = end == n and tail_size < bs                        # short final batch?

        if is_tail and tail_size <= drop_tail_below:
            state.clear()
            state.update(new_epoch_state(n, X.device))               # drop too-small tail
            continue

        state["pos"] = end                                           # advance epoch pointer
        idx = state["perm"][pos:end]                                 # batch indices
        return X[idx], y[idx]


# ======================================================================================
# Evaluation
# ======================================================================================

def evaluate_state(X_loss_t, y_loss_t, X_eval_np, y_eval_np, b, a, c, args):
    """
    Evaluate current state.

    The loss is computed on X_loss_t/y_loss_t.
    The prediction error is computed on X_eval_np/y_eval_np.
    """
    with torch.no_grad():
        loss, m, p, w, eff = bc_loss(
            X_loss_t, y_loss_t, b, a, c,
            args.gamma, args.delta, args.w_floor, args.w_floor_tau
        )

        eff_np = eff.detach().cpu().numpy()                          # coefficient vector
        m_np = m.detach().cpu().numpy()                               # active probabilities
        p_np = p.detach().cpu().numpy()                               # sign probabilities
        q_np = 2.0 * p_np - 1.0                                      # signed mean

        err = relerr_np(y_eval_np, X_eval_np @ eff_np)                # relative L2 error
        rho_m = float(np.mean(m_np))                                  # mean active probability
        rho_eff = float(np.mean(np.abs(m_np * q_np)))                 # BC soft effective density
        n_eff = rho_eff * X_eval_np.shape[1]                          # effective selected count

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
        "rho_eff": rho_eff,
        "n_eff": n_eff,
        "eff": eff_np,
        "m": m_np,
        "p": p_np,
        "w": w.detach().cpu().numpy(),
    }


# ======================================================================================
# Training one split
# ======================================================================================

def train_curve(Xtr_np, ytr_np, Xval_np, yval_np, args, seed):
    """
    Train on one CV training fold and record validation error over time.
    """
    np.random.seed(seed)                                              # numpy reproducibility
    torch.manual_seed(seed)                                           # torch reproducibility
    if torch.cuda.is_available() and args.device == "cuda":
        torch.cuda.manual_seed_all(seed)                              # cuda reproducibility

    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")

    Xtr = torch.tensor(Xtr_np, dtype=torch.float32, device=device)     # train X tensor
    ytr = torch.tensor(ytr_np, dtype=torch.float32, device=device)     # train y tensor

    p_dim = Xtr_np.shape[1]                                           # number of features
    b, a, c = make_init(p_dim, device, args)                          # initialize parameters

    opt = torch.optim.AdamW([b, a, c], lr=args.lr, weight_decay=0.0)   # AdamW optimizer
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(            # cosine LR schedule
        opt, T_max=args.steps, eta_min=args.lr_final
    )

    mb_state = {}                                                     # minibatch epoch state
    steps, val_errs, hard_val_errs, hardKs, n_effs, train_losses = [], [], [], [], [], []  # tracked curves
    diagnostic_rows = []                                               # optional diagnostic rows

    for step in range(args.steps):
        Xb, yb = minibatch_or_fullbatch(                               # get current batch
            Xtr, ytr, args.batch_size,
            drop_tail_below=args.drop_tail_below,
            state=mb_state,
        )

        opt.zero_grad(set_to_none=True)                                # clear old gradients
        loss, m, p, w, eff = bc_loss(                                  # BC free energy
            Xb, yb, b, a, c,
            args.gamma, args.delta, args.w_floor, args.w_floor_tau
        )
        loss.backward()                                                # backpropagate
        opt.step()                                                     # update parameters
        scheduler.step()                                               # update learning rate

        with torch.no_grad():
            a.clamp_(-20, 20)                                          # avoid exact m=0/1
            c.clamp_(-20, 20)                                          # avoid exact p=0/1
            b.clamp_(-30, 30)                                          # avoid extreme w

        if step % args.eval_every == 0 or step == args.steps - 1:
            E = evaluate_state(Xtr, ytr, Xval_np, yval_np, b, a, c, args)
            steps.append(step)
            val_errs.append(E["err"])
            hard_val_errs.append(E["hard_err"])
            hardKs.append(E["hardK"])
            n_effs.append(E["n_eff"])
            train_losses.append(E["loss"])

            if args.save_diagnostics:
                diag_every = int(args.diagnostic_every) if int(args.diagnostic_every) > 0 else int(args.eval_every)
                if step % diag_every == 0 or step == args.steps - 1:
                    diag = bc_diagnostic_metrics_torch(
                        Xtr, ytr, b, a, c, args,
                        step=step,
                        err=E["err"],
                        tag="cv_fold_train_loss_state",
                    )
                    diag["n_eff_eval"] = float(E["n_eff"])
                    diagnostic_rows.append(diag)

                    if args.diagnostic_print:
                        print(
                            "DIAG "
                            f"step={diag['step']} err={diag['err']:.6g} "
                            f"loss={diag['loss']:.6g} logdata={diag['logdata']:.6g} "
                            f"rss={diag['rss']:.6g} varcorr={diag['varcorr']:.6g} "
                            f"neg_entropy={diag['neg_entropy']:.6g} penalty={diag['penalty']:.6g} "
                            f"softK={diag['softK_wfloor']:.3f} hardK={diag['hardK_wfloor']} "
                            f"sum_m={diag['sum_m']:.3f} median_m={diag['median_m']:.4g} "
                            f"max_m={diag['max_m']:.4g} median_p={diag['median_p']:.4g}",
                            flush=True,
                        )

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
    np.random.seed(seed)                                              # numpy reproducibility
    torch.manual_seed(seed)                                           # torch reproducibility
    if torch.cuda.is_available() and args.device == "cuda":
        torch.cuda.manual_seed_all(seed)                              # cuda reproducibility

    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")

    Xtrain = torch.tensor(Xtrain_np, dtype=torch.float32, device=device)
    ytrain = torch.tensor(ytrain_np, dtype=torch.float32, device=device)

    p_dim = Xtrain_np.shape[1]                                        # number of features
    b, a, c = make_init(p_dim, device, args)                          # initialize parameters

    opt = torch.optim.AdamW([b, a, c], lr=args.lr, weight_decay=0.0)   # optimizer
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(            # same schedule as CV
        opt, T_max=args.steps, eta_min=args.lr_final
    )

    mb_state = {}                                                     # minibatch epoch state

    for step in range(selected_step + 1):
        Xb, yb = minibatch_or_fullbatch(                               # get current batch
            Xtrain, ytrain, args.batch_size,
            drop_tail_below=args.drop_tail_below,
            state=mb_state,
        )

        opt.zero_grad(set_to_none=True)                                # clear gradients
        loss, m, p, w, eff = bc_loss(                                  # BC free energy
            Xb, yb, b, a, c,
            args.gamma, args.delta, args.w_floor, args.w_floor_tau
        )
        loss.backward()                                                # backpropagate
        opt.step()                                                     # update parameters
        scheduler.step()                                               # update learning rate

        with torch.no_grad():
            a.clamp_(-20, 20)                                          # stable logits
            c.clamp_(-20, 20)
            b.clamp_(-30, 30)

    train_E = evaluate_state(Xtrain, ytrain, Xtrain_np, ytrain_np, b, a, c, args)
    test_E = evaluate_state(Xtrain, ytrain, Xtest_np, ytest_np, b, a, c, args)

    return {
        "selected_step": int(selected_step),
        "train_loss": train_E["loss"],
        "train_err": train_E["err"],
        "test_err": test_E["err"],
        "rho_m": train_E["rho_m"],
        "rho_eff": train_E["rho_eff"],
        "n_eff": train_E["n_eff"],
        "eff": train_E["eff"].astype(np.float32),
        "m": train_E["m"].astype(np.float32),
        "p": train_E["p"].astype(np.float32),
        "w": train_E["w"].astype(np.float32),
    }


# ======================================================================================
# Main
# ======================================================================================

def parse_args():
    ap = argparse.ArgumentParser()

    ap.add_argument("--data-npz", required=True)                       # input prepared dataset
    ap.add_argument("--outdir", required=True)                         # output directory
    ap.add_argument("--repeat-index", type=int, required=True)         # outer split index
    ap.add_argument("--init-repeat", type=int, default=0)              # initialization repeat id

    ap.add_argument("--gamma", type=float, default=3.0)                # BC sparsity penalty
    ap.add_argument("--delta", type=float, default=0.0)                # BC signed-field parameter

    # Separate initialization controls for b, a, c.
    # Defaults reproduce the recent useful setting:
    #   b ~ U(-0.2,0.2)
    #   a ~ U(-0.2,0.2), so m starts near 0.5
    #   c ~ U(-0.2,0.2), so p starts near 0.5, or you could also try +/-2 + 0.2*N(0,1), so p starts polarized
    ap.add_argument("--init-b", default="u", choices=["u", "zero", "const", "pol"])       # b init kind
    ap.add_argument("--init-b-value", type=float, default=0.2)                            # b init scale/value
    ap.add_argument("--init-b-noise", type=float, default=0.0)                            # b pol noise

    ap.add_argument("--init-a", default="u", choices=["u", "zero", "const", "pol"])       # a init kind
    ap.add_argument("--init-a-value", type=float, default=0.2)                            # a init scale/value
    ap.add_argument("--init-a-noise", type=float, default=0.0)                            # a pol noise

    ap.add_argument("--init-c", default="u", choices=["u", "zero", "const", "pol"])     # c init kind
    ap.add_argument("--init-c-value", type=float, default=0.2)                            # c pol value
    ap.add_argument("--init-c-noise", type=float, default=0.0)                            # c pol noise

    ap.add_argument("--kfold", type=int, default=5)                    # inner CV folds
    ap.add_argument("--steps", type=int, default=3000)                 # max training steps
    ap.add_argument("--lr", type=float, default=0.03)                  # initial learning rate
    ap.add_argument("--lr-final", type=float, default=1e-5)            # final cosine LR
    ap.add_argument("--eval-every", type=int, default=50)             # CV evaluation interval

    ap.add_argument("--batch-size", type=int, default=999999)          # <=0 or >=n mean full batch
    ap.add_argument("--drop-tail-below", type=int, default=2)          # drop tiny minibatch tail

    ap.add_argument("--w-floor", type=float, default=0.01)             # smooth floor for w
    ap.add_argument("--w-floor-tau", type=float, default=1e-3)         # smooth-floor softness

    ap.add_argument("--base-seed", type=int, default=260514)           # base random seed
    ap.add_argument("--device", default="cpu")                       # cuda or cpu

    # Optional diagnostics. Default is OFF, so behavior and saved main results
    # remain the same unless explicitly requested.
    ap.add_argument("--save-diagnostics", action="store_true")         # save diagnostic CSVs
    ap.add_argument("--diagnostic-print", action="store_true")         # print diagnostic rows during CV
    ap.add_argument("--diagnostic-every", type=int, default=0)          # 0 means use eval_every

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
        f"bc_smoothfloor_cvrefit_repeat{args.repeat_index:03d}"
        f"_init{args.init_repeat:03d}"
        f"_gamma{args.gamma:g}"
        f"_b{args.init_b}{args.init_b_value:g}n{args.init_b_noise:g}"
        f"_a{args.init_a}{args.init_a_value:g}n{args.init_a_noise:g}"
        f"_c{args.init_c}{args.init_c_value:g}n{args.init_c_noise:g}.npz"
    )

    if outfile.exists() and outfile.stat().st_size > 0:
        print("SKIP existing:", outfile, flush=True)
        return

    D = np.load(args.data_npz, allow_pickle=True)                     # load prepared dataset

    Xouter = D["X"][args.repeat_index].astype(np.float32)             # outer train X
    youter = D["y"][args.repeat_index].astype(np.float32)             # outer train y
    Xtest = D["Xtest"][args.repeat_index].astype(np.float32)          # outer test X
    ytest = D["ytest"][args.repeat_index].astype(np.float32)          # outer test y

    n, p_dim = Xouter.shape                                           # train size and feature count

    seed_raw = args.base_seed + 100000 * args.init_repeat + args.repeat_index
    seed = int(seed_raw % (2**32 - 1))

    print("=" * 100, flush=True)
    print("BC smooth-floor CV-refit training", flush=True)
    print("data:", args.data_npz, flush=True)
    print("repeat_index:", args.repeat_index, "init_repeat:", args.init_repeat, flush=True)
    print("outer train:", Xouter.shape, "outer test:", Xtest.shape, flush=True)
    print("gamma:", args.gamma, "delta:", args.delta, flush=True)
    print(
        "init:",
        f"b={args.init_b}{args.init_b_value:g},noise={args.init_b_noise:g}",
        f"a={args.init_a}{args.init_a_value:g},noise={args.init_a_noise:g}",
        f"c={args.init_c}{args.init_c_value:g},noise={args.init_c_noise:g}",
        flush=True,
    )

    print("w_floor:", args.w_floor, "w_floor_tau:", args.w_floor_tau, flush=True)
    print("kfold:", args.kfold, "steps:", args.steps, "eval_every:", args.eval_every, flush=True)
    print("batch_size:", args.batch_size, "drop_tail_below:", args.drop_tail_below, flush=True)
    print("lr:", args.lr, "lr_final:", args.lr_final, "seed:", seed, "seed_raw:", seed_raw, flush=True)
    print("=" * 100, flush=True)

    rng = np.random.default_rng(seed + 999)                           # fold split RNG
    perm = rng.permutation(n)                                         # shuffled sample indices
    folds = np.array_split(perm, args.kfold)                          # k approximately equal folds

    fold_curves = []                                                  # store all fold curves
    common_steps = None                                               # evaluation step grid
    all_cv_diagnostic_rows = []                                       # optional diagnostics across folds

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

        if args.save_diagnostics:
            for row in curve.get("diagnostic_rows", []):
                row = dict(row)
                row["fold"] = int(k)
                row["repeat_index"] = int(args.repeat_index)
                row["init_repeat"] = int(args.init_repeat)
                row["gamma"] = float(args.gamma)
                all_cv_diagnostic_rows.append(row)

        if common_steps is None:
            common_steps = curve["steps"]
        else:
            assert np.array_equal(common_steps, curve["steps"])

        best_j = int(np.argmin(curve["val_errs"]))
        print(
            f"fold {k}: best_step={curve['steps'][best_j]} "
            f"best_val={curve['val_errs'][best_j]:.6g} "
            f"n_eff={curve['n_effs'][best_j]:.6g}",
            flush=True,
        )

    val_mat = np.vstack([c["val_errs"] for c in fold_curves])          # folds x eval_times
    hard_val_mat = np.vstack([c["hard_val_errs"] for c in fold_curves]) # folds x eval_times hard-pruned val error
    hardK_mat = np.vstack([c["hardKs"] for c in fold_curves])           # folds x eval_times hard K
    neff_mat = np.vstack([c["n_effs"] for c in fold_curves])           # folds x eval_times
    loss_mat = np.vstack([c["train_losses"] for c in fold_curves])     # folds x eval_times

    mean_cv_val = val_mat.mean(axis=0)                                # mean CV validation error
    std_cv_val = val_mat.std(axis=0, ddof=1) if args.kfold > 1 else np.zeros_like(mean_cv_val)
    mean_cv_hardval = hard_val_mat.mean(axis=0)                       # mean hard-pruned CV validation error
    std_cv_hardval = hard_val_mat.std(axis=0, ddof=1) if args.kfold > 1 else np.zeros_like(mean_cv_hardval)
    mean_cv_hardK = hardK_mat.mean(axis=0)                            # mean hardK across folds
    std_cv_hardK = hardK_mat.std(axis=0, ddof=1) if args.kfold > 1 else np.zeros_like(mean_cv_hardK)
    mean_cv_neff = neff_mat.mean(axis=0)                               # mean soft effective size
    std_cv_neff = neff_mat.std(axis=0, ddof=1) if args.kfold > 1 else np.zeros_like(mean_cv_neff)

    if args.select_metric == "hardval":
        best_j = int(np.argmin(mean_cv_hardval))                      # choose step by hard-pruned CV error
    else:
        best_j = int(np.argmin(mean_cv_val))                          # choose step by mean soft CV error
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
        f"n_eff={refit['n_eff']:.6g}",
        flush=True,
    )

    np.savez_compressed(
        outfile,
        method="BC_smoothfloor_cvrefit",
        data_npz=args.data_npz,
        repeat_index=args.repeat_index,
        init_repeat=args.init_repeat,
        seed=seed,
        gamma=args.gamma,
        delta=args.delta,
        init_b=np.array(args.init_b),
        init_b_value=args.init_b_value,
        init_b_noise=args.init_b_noise,
        init_a=np.array(args.init_a),
        init_a_value=args.init_a_value,
        init_a_noise=args.init_a_noise,
        init_c=np.array(args.init_c),
        init_c_value=args.init_c_value,
        init_c_noise=args.init_c_noise,
        kfold=args.kfold,
        steps=args.steps,
        lr=args.lr,
        lr_final=args.lr_final,
        eval_every=args.eval_every,
        batch_size=args.batch_size,
        drop_tail_below=args.drop_tail_below,
        w_floor=args.w_floor,
        w_floor_tau=args.w_floor_tau,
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
        refit_train_loss=refit["train_loss"],
        refit_train_err=refit["train_err"],
        refit_test_err=refit["test_err"],
        refit_rho_m=refit["rho_m"],
        refit_rho_eff=refit["rho_eff"],
        refit_n_eff=refit["n_eff"],
        eff=refit["eff"],
        m=refit["m"],
        p=refit["p"],
        w=refit["w"],
    )

    if args.save_diagnostics:
        cv_diag_file = outfile.with_suffix(".cv_diagnostics.csv")
        write_diagnostic_csv(cv_diag_file, all_cv_diagnostic_rows)

        final_diag = bc_diagnostic_metrics_np(
            Xouter, youter,
            refit["m"], refit["p"], refit["w"],
            gamma=args.gamma,
            delta=args.delta,
            w_floor=args.w_floor,
            tag="final_refit_outer_train",
        )
        final_diag["repeat_index"] = int(args.repeat_index)
        final_diag["init_repeat"] = int(args.init_repeat)
        final_diag["gamma"] = float(args.gamma)
        final_diag["selected_step"] = int(selected_step)
        final_diag["outer_test_err"] = float(refit["test_err"])
        final_diag["outer_train_err"] = float(refit["train_err"])
        final_diag["refit_n_eff"] = float(refit["n_eff"])

        final_diag_file = outfile.with_suffix(".final_diagnostics.csv")
        write_diagnostic_csv(final_diag_file, [final_diag])

        print("saved diagnostics:", cv_diag_file, flush=True)
        print("saved diagnostics:", final_diag_file, flush=True)

    print("saved:", outfile, flush=True)


if __name__ == "__main__":
    main()
