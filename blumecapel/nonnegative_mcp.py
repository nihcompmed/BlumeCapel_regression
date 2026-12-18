"""Li & Yang (2019 online / 2021 issue), Section 3, equations (8)-(9).

Our transcription of the published multiplicative update, NOT author code.
The indicator I is recomputed from the current iterate before each simultaneous
update. Initialization/stopping are specified separately in the protocol.
No coordinate-descent, line search, refitting, or replacement DCA is used.
"""
import numpy as np
from numba import njit


@njit(cache=True)
def objective(G, c, y2, beta, lam, shape):
    value = .5*y2
    for i in range(len(beta)):
        value -= c[i]*beta[i]
        for j in range(len(beta)):
            value += .5*beta[i]*G[i,j]*beta[j]
        if beta[i] <= shape*lam:
            value += lam*beta[i] - beta[i]**2/(2*shape)
        else:
            value += shape*lam*lam/2
    return value


@njit(cache=True)
def residuals(G, c, beta, lam, shape, zero_tol):
    # Approximate KKT at the declared numerical support threshold. Inactive
    # positive entries are retained in predictions, never hard-pruned here.
    kkt = 0.
    complementarity = 0.
    for i in range(len(beta)):
        grad = -c[i] + max(0.,lam-beta[i]/shape)
        for j in range(len(beta)):
            grad += G[i,j]*beta[j]
        r = abs(grad) if beta[i] > zero_tol else max(0.,-grad)
        kkt = max(kkt,r)
        complementarity = max(complementarity,abs(beta[i]*grad))
    return kkt,complementarity


@njit(cache=True)
def mu_step(Gpos, Gneg, Gdiag, c, beta, lam, shape):
    """Eq. (9), algebraically rationalized when its numerator cancels.

    Returns status 0 normally, 2 for an undefined positive-coordinate update.
    A coordinate already exactly zero stays zero under a multiplicative update.
    """
    p = len(beta)
    result = np.empty(p)
    for i in range(p):
        if beta[i] == 0.:
            result[i] = 0.
            continue
        inside = beta[i] <= shape*lam
        diag = Gdiag[i] - (1./shape if inside else 0.)
        aa = 0.
        cc = 0.
        for j in range(p):
            if j != i:
                aa += Gpos[i,j]*beta[j]
                cc += Gneg[i,j]*beta[j]
        aa += max(diag,0.)*beta[i]
        cc += max(-diag,0.)*beta[i]
        # Tiny negative values can arise from subtracting the old diagonal.
        if aa < 0. and aa > -1e-15: aa = 0.
        if cc < 0. and cc > -1e-15: cc = 0.
        bb = (lam if inside else 0.) - c[i]
        if aa <= 0. or cc < 0.:
            return beta.copy(),2
        disc = np.sqrt(bb*bb+4*aa*cc)
        if bb >= 0.:
            den = bb+disc
            factor = 2*cc/den if den > 0. else 0.
        else:
            factor = (-bb+disc)/(2*aa)
        result[i] = beta[i]*factor
        if not np.isfinite(result[i]) or result[i] < 0.:
            return beta.copy(),3
    return result,0


@njit(cache=True)
def solve_mu(G, c, y2, lam, shape, initial, max_iter=100000,
             coef_tol=1e-9, kkt_tol=1e-10, zero_tol=1e-8, check_every=10):
    Gpos=np.maximum(G,0.)
    Gneg=np.maximum(-G,0.)
    diagonal=np.diag(G).copy()
    beta=initial.copy()
    prevobj=objective(G,c,y2,beta,lam,shape)
    max_increase=0.
    increases=0
    final_change=np.inf
    # Status 0 converged, 1 iteration limit, 2 undefined update, 3 nonfinite.
    status=1
    iterations=0
    for iteration in range(1,max_iter+1):
        new,status_step=mu_step(Gpos,Gneg,diagonal,c,beta,lam,shape)
        if status_step:
            # The last iterate may have converged between periodic checks.
            # Verify the same stopping criteria before labeling a 0/0 update
            # as failure. No coefficient is changed or revived here.
            kk_now,comp_now=residuals(G,c,beta,lam,shape,zero_tol)
            if status_step==2 and kk_now<=kkt_tol and comp_now<=kkt_tol and final_change<=coef_tol:
                status=0
            else:
                status=status_step
            break
        iterations=iteration
        final_change=np.max(np.abs(new-beta))/(1.+np.max(np.abs(beta)))
        beta=new
        if iteration % check_every == 0 or iteration == max_iter:
            obj=objective(G,c,y2,beta,lam,shape)
            delta=obj-prevobj
            max_increase=max(max_increase,delta)
            if delta>1e-12*max(1.,abs(prevobj)): increases+=1
            prevobj=obj
            kkt,comp=residuals(G,c,beta,lam,shape,zero_tol)
            if kkt<=kkt_tol and comp<=kkt_tol and final_change<=coef_tol:
                status=0
                break
    kk,comp=residuals(G,c,beta,lam,shape,zero_tol)
    return beta,status,iterations,kk,comp,final_change,max_increase,increases


@njit(cache=True)
def fit_path(G,c,y2,fractions,shape,max_iter,coef_tol,kkt_tol,zero_tol,init_value):
    p=len(c)
    alpha_max=0.
    for j in range(p):
        z=max(c[j],0.)
        alpha_max=max(alpha_max,z,z/np.sqrt(shape*G[j,j]))
    alpha_max*=1.+1e-10
    n=len(fractions)
    coefs=np.empty((n,p))
    stats=np.empty((n,7))
    # Independent strictly positive start for every lambda. This avoids
    # importing coordinate descent fits and zero-locking along warm paths.
    initial=np.full(p,init_value)
    for k in range(n):
        result=solve_mu(G,c,y2,alpha_max*fractions[k],shape,initial,
                        max_iter,coef_tol,kkt_tol,zero_tol)
        coefs[k]=result[0]
        stats[k,0]=result[1]
        stats[k,1]=result[2]
        stats[k,2]=result[3]
        stats[k,3]=result[4]
        stats[k,4]=result[5]
        stats[k,5]=result[6]
        stats[k,6]=result[7]
    return alpha_max,coefs,stats
