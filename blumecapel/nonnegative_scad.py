"""Our implementation of nonnegative SCAD using simultaneous multiplicative updates.

Model: Xia, Yang & Yang (2023), doi:10.1016/j.amc.2022.127766.
Penalty: Fan & Li (2001). This is not author-released software.
Objective: ||y-X beta||^2/(2*n) + sum SCAD(beta_j; lambda,a), beta>=0.
The quadratic coefficients are derived from this objective, with SCAD
regions recomputed at every iteration. See IMPLEMENTATION_v01.txt.
"""
import numpy as np
from numba import njit


@njit(cache=True)
def penalty(t, lam, shape):
    if t <= lam:
        return lam*t
    if t <= shape*lam:
        return lam*t-(t-lam)**2/(2*(shape-1))
    return (shape+1)*lam*lam/2


@njit(cache=True)
def penalty_derivative(t, lam, shape):
    if t <= lam:
        return lam
    return max(0.,(shape*lam-t)/(shape-1))


@njit(cache=True)
def objective(G, c, y2, beta, lam, shape):
    value = .5*y2
    for i in range(len(beta)):
        value -= c[i]*beta[i]
        for j in range(len(beta)):
            value += .5*beta[i]*G[i,j]*beta[j]
        value += penalty(beta[i],lam,shape)
    return value


@njit(cache=True)
def residuals(G, c, beta, lam, shape, zero_tol):
    kkt, complementarity = 0.,0.
    for i in range(len(beta)):
        grad = -c[i]+penalty_derivative(beta[i],lam,shape)
        for j in range(len(beta)):
            grad += G[i,j]*beta[j]
        r = abs(grad) if beta[i] > zero_tol else max(0.,-grad)
        kkt = max(kkt,r)
        complementarity = max(complementarity,abs(beta[i]*grad))
    return kkt,complementarity


@njit(cache=True)
def mu_step(Gpos, Gneg, Gdiag, c, beta, lam, shape):
    """Quadratic MU for the current SCAD regions, with consistent loss scaling.

    A = G-diag(I_middle)/(a-1).
    b = lambda*I_first + a*lambda*I_middle/(a-1) - c.
    A beta+b equals the gradient of the declared objective at current beta.
    Rationalizing the numerator avoids cancellation; it does not change MU.
    Exact zero coefficients remain zero. Undefined positive updates fail.
    """
    p = len(beta)
    result = np.empty(p)
    for i in range(p):
        if beta[i] == 0.:
            result[i] = 0.
            continue
        first = beta[i] <= lam
        middle = beta[i] > lam and beta[i] <= shape*lam
        diag = Gdiag[i]-(1./(shape-1) if middle else 0.)
        u,v = 0.,0.
        for j in range(p):
            if j != i:
                u += Gpos[i,j]*beta[j]
                v += Gneg[i,j]*beta[j]
        u += max(diag,0.)*beta[i]
        v += max(-diag,0.)*beta[i]
        b = (lam if first else (shape*lam/(shape-1) if middle else 0.))-c[i]
        if u <= 0. or v < 0.:
            return beta.copy(),2
        disc = np.sqrt(b*b+4*u*v)
        if b >= 0.:
            den = b+disc
            factor = 2*v/den if den > 0. else 0.
        else:
            factor = (-b+disc)/(2*u)
        result[i] = beta[i]*factor
        if not np.isfinite(result[i]) or result[i] < 0.:
            return beta.copy(),3
    return result,0


@njit(cache=True)
def solve_mu(G,c,y2,lam,shape,initial,max_iter=20000,
             coef_tol=1e-9,kkt_tol=1e-10,zero_tol=1e-8,check_every=10):
    Gpos,Gneg = np.maximum(G,0.),np.maximum(-G,0.)
    diagonal = np.diag(G).copy()
    beta = initial.copy()
    previous = objective(G,c,y2,beta,lam,shape)
    max_increase,increases = 0.,0
    final_change = np.inf
    status,iterations = 1,0
    # 0 converged, 1 iteration cap, 2 undefined update, 3 nonfinite update.
    for iteration in range(1,max_iter+1):
        new,step_status = mu_step(Gpos,Gneg,diagonal,c,beta,lam,shape)
        if step_status:
            kk,comp = residuals(G,c,beta,lam,shape,zero_tol)
            status = 0 if step_status==2 and kk<=kkt_tol and comp<=kkt_tol and final_change<=coef_tol else step_status
            break
        iterations = iteration
        final_change = np.max(np.abs(new-beta))/(1.+np.max(np.abs(beta)))
        beta = new
        if iteration % check_every == 0 or iteration == max_iter:
            obj = objective(G,c,y2,beta,lam,shape)
            delta = obj-previous
            max_increase = max(max_increase,delta)
            if delta > 1e-12*max(1.,abs(previous)):
                increases += 1
            previous = obj
            kk,comp = residuals(G,c,beta,lam,shape,zero_tol)
            if kk<=kkt_tol and comp<=kkt_tol and final_change<=coef_tol:
                status = 0
                break
    kk,comp = residuals(G,c,beta,lam,shape,zero_tol)
    return beta,status,iterations,kk,comp,final_change,max_increase,increases


@njit(cache=True)
def fit_path(G,c,y2,fractions,shape=3.7,max_iter=20000,
             coef_tol=1e-9,kkt_tol=1e-10,zero_tol=1e-8):
    """Independent paper-initialized fits; no warm start or post-fit refit.

    The lambda grid is a benchmark choice, not a paper recommendation.
    The upper bound is coordinatewise, not a global-optimality certificate.
    """
    upper = 0.
    for j in range(len(c)):
        z = max(c[j],0.)
        upper = max(upper,z,z/np.sqrt((shape+1)*G[j,j]))
    upper *= 1.+1e-10
    initial = np.abs(c)
    coefs = np.empty((len(fractions),len(c)))
    stats = np.empty((len(fractions),7))
    for k in range(len(fractions)):
        result = solve_mu(G,c,y2,upper*fractions[k],shape,initial,
                          max_iter,coef_tol,kkt_tol,zero_tol)
        coefs[k] = result[0]
        stats[k,0] = result[1]
        stats[k,1] = result[2]
        stats[k,2] = result[3]
        stats[k,3] = result[4]
        stats[k,4] = result[5]
        stats[k,5] = result[6]
        stats[k,6] = result[7]
    return upper,coefs,stats


def fit_nonnegative_scad(X,y,lam,shape=3.7,max_iter=20000):
    """Fit raw, uncentered data without intercept or standardization.

    Returns both raw and thresholded coefficients, plus convergence status.
    Callers must not select unconverged fits for a benchmark.
    """
    X,y = np.asarray(X,dtype=np.float64),np.asarray(y,dtype=np.float64)
    if X.ndim!=2 or y.ndim!=1 or X.shape[0]!=len(y) or min(X.shape)==0:
        raise ValueError('Expected nonempty X[n,p] and y[n]')
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError('Inputs must be finite')
    if not np.isfinite(lam) or lam<0 or not np.isfinite(shape) or shape<=2 or max_iter<1:
        raise ValueError('Require lambda>=0, shape>2, and max_iter>=1')
    G,c = np.ascontiguousarray(X.T@X/len(y)),np.ascontiguousarray(X.T@y/len(y))
    if np.any(np.diag(G)<=0):
        raise ValueError('Remove identically zero columns before fitting')
    result = solve_mu(G,c,float(y@y/len(y)),float(lam),float(shape),np.abs(c),int(max_iter))
    beta,status,it,kkt,comp,change,increase,count = result
    retained = np.where(beta>1e-8,beta,0.)
    return dict(raw_coefficients=beta,coefficients=retained,K=int(np.count_nonzero(retained)),
        converged=status==0,status=int(status),iterations=int(it),kkt=float(kkt),
        complementarity=float(comp),relative_change=float(change),
        max_sampled_objective_increase=float(increase),sampled_increase_count=int(count),
        shape=float(shape),lambda_value=float(lam),initialization='abs(X.T@y)/n')
