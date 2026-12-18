"""Our transcription of Wu, Yang & Liu (2014), Section 2, Eqs. (4)-(7).

This is NOT author-released software. DOI: 10.1016/j.csda.2013.08.012.
Objective: ||y-X beta||^2/(2*n) + alpha*sum(beta), beta >= 0.
The paper's lambda_n equals 2*n*alpha. Dividing its QP by 2*n gives
A=X.T@X/n, b=alpha-X.T@y/n and exactly the same simultaneous update.
No sklearn fitting call, coordinate descent, refit, or ridge stabilization.
"""
import numpy as np
from numba import njit


@njit(cache=True)
def mu_step(Gpos, Gneg, c, beta, alpha):
    out = np.empty_like(beta)
    for i in range(len(beta)):
        if beta[i] == 0.:
            out[i] = 0.
            continue
        u, v = 0., 0.
        for j in range(len(beta)):
            u += Gpos[i, j]*beta[j]
            v += Gneg[i, j]*beta[j]
        b = alpha-c[i]
        if u <= 0. or v < 0.:
            return beta.copy(), 2
        disc = np.sqrt(b*b+4.*u*v)
        if b >= 0.:
            # Algebraic rationalization of (-b+sqrt(...))/(2*u).
            den = b+disc
            factor = 2.*v/den if den > 0. else 0.
        else:
            factor = (-b+disc)/(2.*u)
        out[i] = beta[i]*factor
        if not np.isfinite(out[i]) or out[i] < 0.:
            return beta.copy(), 3
    return out, 0


@njit(cache=True)
def residuals(G, c, beta, alpha, zero_tol):
    kkt, comp = 0., 0.
    for i in range(len(beta)):
        grad = alpha-c[i]
        for j in range(len(beta)):
            grad += G[i, j]*beta[j]
        violation = abs(grad) if beta[i] > zero_tol else max(0., -grad)
        kkt = max(kkt, violation)
        comp = max(comp, abs(beta[i]*grad))
    return kkt, comp


@njit(cache=True)
def objective(G, c, y2, beta, alpha):
    value = .5*y2
    for i in range(len(beta)):
        value += (alpha-c[i])*beta[i]
        for j in range(len(beta)):
            value += .5*beta[i]*G[i, j]*beta[j]
    return value


@njit(cache=True)
def solve_mu(G, c, y2, alpha, initial, max_iter=20000,
             coef_tol=1e-9, kkt_tol=1e-10, zero_tol=1e-8, check_every=10):
    Gpos, Gneg = np.maximum(G, 0.), np.maximum(-G, 0.)
    beta = initial.copy()
    previous = objective(G, c, y2, beta, alpha)
    max_increase, increases = 0., 0
    change = np.inf
    status, iterations = 1, 0
    for iteration in range(1, max_iter+1):
        new, error = mu_step(Gpos, Gneg, c, beta, alpha)
        if error:
            status = error
            break
        iterations = iteration
        change = np.max(np.abs(new-beta))/(1.+np.max(np.abs(beta)))
        beta = new
        if iteration % check_every == 0 or iteration == max_iter:
            value = objective(G, c, y2, beta, alpha)
            delta = value-previous
            max_increase = max(max_increase, delta)
            if delta > 1e-12*max(1., abs(previous)):
                increases += 1
            previous = value
            kkt, comp = residuals(G, c, beta, alpha, zero_tol)
            if kkt <= kkt_tol and comp <= kkt_tol and change <= coef_tol:
                status = 0
                break
    kkt, comp = residuals(G, c, beta, alpha, zero_tol)
    return beta, status, iterations, kkt, comp, change, max_increase, increases


@njit(cache=True)
def fit_path(G, c, y2, fractions, initial_scale=1., max_iter=20000,
             coef_tol=1e-9, kkt_tol=1e-10, zero_tol=1e-8):
    """601 independent positive starts by default, with no warm starts.

    The start and grid are disclosed benchmark choices, not paper defaults.
    alpha_max=max(0,max(c)) is the exact convex zero-solution threshold.
    """
    upper = max(0., np.max(c))
    initial = np.full(len(c), initial_scale/len(c))
    coefs = np.empty((len(fractions), len(c)))
    stats = np.empty((len(fractions), 7))
    for k in range(len(fractions)):
        fit = solve_mu(G, c, y2, upper*fractions[k], initial, max_iter,
                       coef_tol, kkt_tol, zero_tol)
        coefs[k] = fit[0]
        stats[k, 0] = fit[1]
        stats[k, 1] = fit[2]
        stats[k, 2] = fit[3]
        stats[k, 3] = fit[4]
        stats[k, 4] = fit[5]
        stats[k, 5] = fit[6]
        stats[k, 6] = fit[7]
    return upper, coefs, stats


def direct_audit(X, y, coefficients, alphas, zero_tol=1e-8):
    """Independent direct-X KKT and feasible-dual certificate, one row per fit.

    Dual objective y.T theta - n*||theta||^2/2, X.T theta <= alpha.
    theta is a feasible rescaling of the residual/n. Unlike a nonconvex
    stationarity check, this gap bounds convex objective suboptimality.
    A small gap alone does not guarantee identical support at a knot.
    """
    beta = np.atleast_2d(coefficients)
    alphas = np.broadcast_to(np.asarray(alphas), (len(beta),))
    residual = y[:, None]-X@beta.T
    correlations = X.T@residual/len(y)
    gradient = alphas[:, None]-correlations.T
    kkt = np.max(np.where(beta > zero_tol, np.abs(gradient),
                          np.maximum(-gradient, 0.)), axis=1)
    comp = np.max(np.abs(beta*gradient), axis=1)
    primal = np.mean(residual**2, axis=0)/2.+alphas*beta.sum(axis=1)
    maxcorr = np.max(correlations, axis=0)
    scale = np.ones(len(beta))
    need = maxcorr > alphas
    scale[need] = alphas[need]/maxcorr[need]
    theta = residual*scale[None, :]/len(y)
    dual = y@theta-len(y)*np.sum(theta**2, axis=0)/2.
    dual_violation = np.maximum(np.max(X.T@theta, axis=0)-alphas, 0.)
    return dict(kkt=kkt, complementarity=comp, objective=primal,
                dual_objective=dual, duality_gap=primal-dual,
                dual_feasibility_violation=dual_violation)
