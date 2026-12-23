"""
nv_core.py -- batched solvers for the newsvendor experiments of Section 5 (numerics).

Model (normalised).  Demand levels s_i = i/d, i = 1..d; order quantity x in [0, 1]; loss
    h(x, s) = kappa*x + rho*x^2 - p*min(x, s),
cost c(x, theta) = sum_i h(x, s_i) theta_i; the data enter only through the empirical measure z = Z_n.

Every worst-case problem is reduced to one- or two-level scalar root finding (bisection / golden section) that is
vectorised over a leading "path" axis and, for the regret objective, over a grid of competitor decisions y.  Every
array has the demand support as its LAST axis.

Conventions
-----------
KL(z||theta) = sum_{i: z_i>0} z_i log(z_i/theta_i)       (Sanov rate; the paper's ent_theta(z))
penalty family  linv(y) = (exp(beta*y)-1)/beta + alpha*y   (the paper's inverse penalty ell_{alpha,beta}^{-1})
"""
import numpy as np
np.seterr(divide="ignore", invalid="ignore", over="ignore")

# ----------------------------------------------------------------------------
# model
# ----------------------------------------------------------------------------
class Newsvendor:
    """
    Normalised newsvendor: order quantity x in [0,1] and demand s_i = i/d, i = 1..d, are fractions
    of the maximal demand, so that costs are O(1) for every support size d (the penalty scale is then
    comparable across d).
    """
    def __init__(self, d, kappa=1.0, p=1.65, rho=0.02):
        self.d, self.kappa, self.p, self.rho = d, kappa, p, rho
        self.s = np.arange(1, d + 1, dtype=float) / d

    def h(self, x):
        """x: array (...). Returns h(x, .) with shape (..., d)."""
        x = np.asarray(x, dtype=float)[..., None]
        return self.kappa * x + self.rho * x ** 2 - self.p * np.minimum(x, self.s)

    def cost(self, x, theta):
        return (self.h(x) * theta).sum(-1)

    def optimal_cost(self, theta):
        """min_y c(y, theta) for theta of shape (..., d): breakpoints s_i, then golden refinement."""
        yg = np.arange(0, self.d + 1, dtype=float) / self.d
        cg = (self.h(yg)[(None,) * (theta.ndim - 1)] * theta[..., None, :]).sum(-1)   # (..., Y)
        j = np.argmin(cg, -1)
        lo = np.clip(yg[j] - 1.0 / self.d, 0, 1); hi = np.clip(yg[j] + 1.0 / self.d, 0, 1)
        _, v = golden_min(lambda y: self.cost(y, theta), lo, hi, iters=25)
        return np.minimum(cg.min(-1), v)

    def regret(self, x, theta):
        return self.cost(x, theta) - self.optimal_cost(theta)


# ----------------------------------------------------------------------------
# generic 1-D optimisation, batched
# ----------------------------------------------------------------------------
_GR = (np.sqrt(5.0) - 1) / 2

def golden_min(f, lo, hi, iters=40):
    """Golden-section minimisation of a batched unimodal f on [lo, hi] (elementwise arrays)."""
    lo = np.array(lo, dtype=float); hi = np.array(hi, dtype=float)
    a = hi - _GR * (hi - lo); b = lo + _GR * (hi - lo)
    fa, fb = f(a), f(b)
    for _ in range(iters):
        left = fa < fb                                   # minimiser in [lo, b]
        hi_n = np.where(left, b, hi); lo_n = np.where(left, lo, a)
        a_n = np.where(left, hi_n - _GR * (hi_n - lo_n), b)
        b_n = np.where(left, a, lo_n + _GR * (hi_n - lo_n))
        fnew = f(np.where(left, a_n, b_n))               # one new evaluation
        fa_n = np.where(left, fnew, fb); fb_n = np.where(left, fa, fnew)
        lo, hi, a, b, fa, fb = lo_n, hi_n, a_n, b_n, fa_n, fb_n
    x = (lo + hi) / 2
    return x, f(x)


# ----------------------------------------------------------------------------
# penalty
# ----------------------------------------------------------------------------
def linv(y, beta, alpha):
    e = np.clip(beta * y, None, 700.0)
    return (np.exp(e) - 1.0) / beta + alpha * y

def dlinv(y, beta, alpha):
    return np.exp(np.clip(beta * y, None, 700.0)) + alpha


# ----------------------------------------------------------------------------
# entropic worst case:  max_theta { h.theta - lam * KL(z||theta) }   (Theta = simplex)
# ----------------------------------------------------------------------------
def _worst_case(hv, z, lam, iters=20):
    """
    KKT solution of max_{theta in Delta_d} h.theta - lam*KL(z||theta).
    On supp(z): theta_i = lam z_i/(nu - h_i) with sum = 1; mass off supp(z) may sit on argmax h.
    nu is found by Newton's method on the convex decreasing f(nu) = sum z_i/(nu-h_i) - 1/lam,
    started at nu_0 = max_supp h + lam*z_max (where f >= 0), which converges monotonically.
    hv, z: (..., d) broadcastable; lam: (...) or (..., 1).
    Returns theta (..., d), KL (...), value h.theta (...).
    """
    lam = np.asarray(lam, dtype=float)
    if lam.ndim < hv.ndim:
        lam = lam[..., None]
    supp = z > 0
    hz = np.where(supp, hv, -np.inf)
    hmax_z = hz.max(-1, keepdims=True)
    zmax = np.where(hz == hmax_z, z, 0.0).max(-1, keepdims=True)
    hoff = np.where(supp, -np.inf, hv).max(-1, keepdims=True)         # -inf if none
    nu = hmax_z + lam * zmax
    for _ in range(iters):
        den = nu - hv
        f = np.where(supp, z / den, 0.0).sum(-1, keepdims=True) - 1.0 / lam
        fp = -np.where(supp, z / den ** 2, 0.0).sum(-1, keepdims=True)
        nu = nu - f / fp
    nu_supp = nu
    nu = np.maximum(nu_supp, hoff)
    theta = np.where(supp, lam * z / (nu - hv), 0.0)
    m_off = np.clip(1.0 - theta.sum(-1, keepdims=True), 0.0, None)
    off_mass = hoff > nu_supp
    idx = np.argmax(np.where(supp, -np.inf, hv), axis=-1)             # argmax off support
    onehot = np.eye(hv.shape[-1])[idx]
    theta = theta + np.where(off_mass, m_off, 0.0) * onehot
    KL = np.where(supp, z * np.log((nu - hv) / lam), 0.0).sum(-1)
    val = (hv * theta).sum(-1)
    return theta, KL, val


def ent_soft(hv, z, r, beta, alpha, iters=24):
    """G(h, z) = max_theta { h.theta - linv(KL(z||theta) - r) }.  Returns (value, theta)."""
    _, KLa, _ = _worst_case(hv, z, np.full(hv.shape[:-1], float(alpha)))
    lo = np.full(hv.shape[:-1], np.log(alpha))
    hi = np.log(alpha + np.exp(np.clip(beta * (KLa - r), None, 700.0)))
    for _ in range(iters):
        mid = 0.5 * (lo + hi); lam = np.exp(mid)
        _, KL, _ = _worst_case(hv, z, lam)
        phi = lam - dlinv(KL - r, beta, alpha)
        hi = np.where(phi > 0, mid, hi); lo = np.where(phi > 0, lo, mid)
    lam = np.exp(0.5 * (lo + hi))
    theta, KL, val = _worst_case(hv, z, lam)
    return val - linv(KL - r, beta, alpha), theta


def ent_hard(hv, z, r, iters=50):
    """sup_{theta in Delta_d : KL(z||theta) <= r} h.theta   (rate-function ball, Van Parys et al.)."""
    s = np.maximum(1.0, hv.max(-1) - hv.min(-1))
    lo = np.log(1e-9 * s); hi = np.log(1e9 * s)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        _, KL, _ = _worst_case(hv, z, np.exp(mid))
        lo = np.where(KL > r, mid, lo); hi = np.where(KL > r, hi, mid)
    theta, KL, val = _worst_case(hv, z, np.exp(hi))       # KL(exp(hi)) <= r (feasible side)
    return val, theta


# ----------------------------------------------------------------------------
# robust (aleatoric) versions.  B_theta(R) = (1-R) theta + R Delta_d  (contamination ball),
# I^RENT_theta(z) = min_{w in B_theta(R)} KL(z||w).   By LP duality
#     max_{theta: w in B_theta(R)} h.theta = min_s { s + sum_i (h_i - s)_+ w_i / (1-R) },
# hence (Sion)  G^RENT(h,z) = min_s { s + G^ENT( (h-s)_+/(1-R), z ) }.
# ----------------------------------------------------------------------------
def _rent_reduce(hv, z, R, inner, n_grid=32, iters=10):
    """min_s { s + inner((h-s)_+/(1-R), z) } over s in [min h, max h]; convex in s.
    Grid of n_grid points evaluated in one batched call, then golden refinement on the bracket."""
    lo = hv.min(-1); hi = hv.max(-1)
    t = np.linspace(0.0, 1.0, n_grid)
    S = lo[..., None] + t * (hi - lo)[..., None]                           # (..., S)
    ht = np.clip(hv[..., None, :] - S[..., None], 0.0, None) / (1.0 - R)  # (..., S, d)
    vals = S + inner(ht, z[..., None, :])                                 # (..., S)
    j = np.argmin(vals, -1)
    step = (hi - lo) / (n_grid - 1)
    lo2 = np.take_along_axis(S, np.maximum(j - 1, 0)[..., None], -1)[..., 0]
    hi2 = np.take_along_axis(S, np.minimum(j + 1, n_grid - 1)[..., None], -1)[..., 0]
    def obj(s):
        return s + inner(np.clip(hv - s[..., None], 0.0, None) / (1.0 - R), z)
    _, vref = golden_min(obj, lo2, hi2, iters=iters)
    return np.minimum(vals.min(-1), vref)

def rent_soft(hv, z, r, beta, alpha, R):
    return _rent_reduce(hv, z, R, lambda ht, zz: ent_soft(ht, zz, r, beta, alpha)[0])

def rent_hard(hv, z, r, R):
    return _rent_reduce(hv, z, R, lambda ht, zz: ent_hard(ht, zz, r)[0])


# ----------------------------------------------------------------------------
# baselines (cost-based, standard ambiguity sets around the empirical measure)
# ----------------------------------------------------------------------------
def kl_dro(hv, z, eps, iters=60):
    """sup_{KL(theta||z) <= eps} h.theta = min_{lam>0} lam*eps + lam*log sum_i z_i exp(h_i/lam)  (Ben-Tal et al. 2013)."""
    s = np.maximum(1.0, hv.max(-1) - hv.min(-1))
    logz = np.where(z > 0, np.log(np.where(z > 0, z, 1.0)), -np.inf)
    def obj(loglam):
        lam = np.exp(loglam)[..., None]
        a = logz + hv / lam
        m = a.max(-1, keepdims=True)
        lse = (m + np.log(np.exp(a - m).sum(-1, keepdims=True)))[..., 0]
        return lam[..., 0] * eps + lam[..., 0] * lse
    _, val = golden_min(obj, np.log(1e-4 * s), np.log(1e4 * s), iters=iters)
    return val

def wass_dro(hv, z, eps, iters=60):
    """sup_{W_1(theta,z) <= eps} h.theta on support {1..d} with |i-j| ground cost:
       min_{lam>=0} lam*eps + sum_i z_i max_j (h_j - lam |i-j|)   (Mohajerin Esfahani & Kuhn 2018)."""
    d = hv.shape[-1]
    D = np.abs(np.arange(d)[:, None] - np.arange(d)[None, :]).astype(float)
    def obj(lam):
        M = hv[..., None, :] - lam[..., None, None] * D               # (..., i, j)
        return lam * eps + (z * M.max(-1)).sum(-1)
    lam_max = hv.max(-1) - hv.min(-1) + 1e-12
    _, val = golden_min(obj, np.zeros_like(lam_max), lam_max, iters=iters)
    return val


# ----------------------------------------------------------------------------
# decision rules:  X(z) = argmin_x G(x, z)   (golden section over x in [0, 1])
# ----------------------------------------------------------------------------
def _regret_lift(nv, x, z, inner, y_iters=8):
    """max_y inner(h(x,.) - h(y,.), z): the competitor y runs over the breakpoint grid {0, 1/d, ..., 1}; if y_iters > 0
    the best grid point is refined by y_iters golden-section steps on its two neighbouring cells (y_iters = 0: grid only)."""
    ygrid = np.arange(0, nv.d + 1, dtype=float) / nv.d
    hx = nv.h(x)                                                      # (K, d)
    hy = nv.h(ygrid)                                                  # (Y, d)
    vals = inner(hx[:, None, :] - hy[None, :, :], z[:, None, :])     # (K, Y)
    j = np.argmax(vals, axis=-1)
    if y_iters == 0:
        return vals.max(-1)
    lo = np.clip(ygrid[j] - 1.0 / nv.d, 0, 1); hi = np.clip(ygrid[j] + 1.0 / nv.d, 0, 1)
    _, vref = golden_min(lambda y: -inner(hx - nv.h(y), z), lo, hi, iters=y_iters)
    return np.maximum(vals.max(-1), -vref)

# Solver settings (iteration counts).  FULL is used everywhere except in the two robust experiments at d = 50, which
# use REDUCED to keep the run time at days instead of weeks (experiment ACC measures what this costs in accuracy).
FULL = dict(x_iters=26, soft_iters=24, hard_iters=50, s_grid=32, s_iters=10)
REDUCED = dict(x_iters=18, soft_iters=16, hard_iters=30, s_grid=16, s_iters=6)
PLUGIN_RADIUS = 1e-9          # the robust plug-in is the hard RENT-ball regret rule with radius 0 (numerically 1e-9)

def decide(nv, z, method, solver=None, y_iters=None, **kw):
    """
    Decision rule X(z) = argmin_{x in [0,1]} G(x, z) by golden section (G is convex in x for every method).
    z: (K, d) empirical measures, one row per path.  Returns the decisions x (K,) and the values G(x, z) (K,), which
    are the certificates of the rule.

    method   objective G(x, z)                                                   parameters in kw
    saa      c(x, z)                                                             -
    soft_c   max_theta { c(x,theta)      - linv(KL(z||theta) - r) }              r, beta, alpha
    soft_r   max_theta { Regret(x,theta) - linv(KL(z||theta) - r) }              r, beta, alpha
    hard_c   max { c(x,theta)      : KL(z||theta) <= r }                         r
    hard_r   max { Regret(x,theta) : KL(z||theta) <= r }                         r
    rsoft_c, rsoft_r, rhard_c, rhard_r   the same with the robust rate I^RENT (contamination radius R)      + R
    rplugin  max { Regret(x,theta) : z in B_theta(R) }   (= rhard_r with r = 0)  R
    kl       max { c(x,theta) : KL(theta||z) <= eps }                            eps
    wass     max { c(x,theta) : W_1(theta, z) <= eps }                           eps

    solver: dict overriding entries of FULL (iteration counts).
    y_iters: golden steps refining the competitor y of the regret objective beyond the breakpoint grid;
             None = 8 for soft_r / hard_r and 2 for the robust regret rules.
    """
    K = z.shape[0]
    S = dict(FULL); S.update(solver or {})
    r, beta, alpha, R, eps = kw.get('r'), kw.get('beta'), kw.get('alpha'), kw.get('R'), kw.get('eps')
    y_plain = 8 if y_iters is None else y_iters
    y_robust = 2 if y_iters is None else y_iters
    soft = lambda hh, zz: ent_soft(hh, zz, r, beta, alpha, iters=S['soft_iters'])[0]
    hard = lambda hh, zz: ent_hard(hh, zz, r, iters=S['hard_iters'])[0]
    plug = lambda hh, zz: ent_hard(hh, zz, PLUGIN_RADIUS, iters=S['hard_iters'])[0]
    def rent(inner):                      # robust worst case from the non-robust one (reduction lemma)
        return lambda hh, zz: _rent_reduce(hh, zz, R, inner, n_grid=S['s_grid'], iters=S['s_iters'])
    if method == 'saa':
        G = lambda x: nv.cost(x, z)
    elif method == 'soft_c':
        G = lambda x: soft(nv.h(x), z)
    elif method == 'hard_c':
        G = lambda x: hard(nv.h(x), z)
    elif method == 'rsoft_c':
        G = lambda x: rent(soft)(nv.h(x), z)
    elif method == 'rhard_c':
        G = lambda x: rent(hard)(nv.h(x), z)
    elif method == 'soft_r':
        G = lambda x: _regret_lift(nv, x, z, soft, y_iters=y_plain)
    elif method == 'hard_r':
        G = lambda x: _regret_lift(nv, x, z, hard, y_iters=y_plain)
    elif method == 'rsoft_r':
        G = lambda x: _regret_lift(nv, x, z, rent(soft), y_iters=y_robust)
    elif method == 'rhard_r':
        G = lambda x: _regret_lift(nv, x, z, rent(hard), y_iters=y_robust)
    elif method == 'rplugin':
        G = lambda x: _regret_lift(nv, x, z, rent(plug), y_iters=y_robust)
    elif method == 'kl':
        G = lambda x: kl_dro(nv.h(x), z, eps)
    elif method == 'wass':
        G = lambda x: wass_dro(nv.h(x), z, eps)
    else:
        raise ValueError(method)
    x, u = golden_min(G, np.zeros(K), np.ones(K), iters=S['x_iters'])
    return x, u


# ----------------------------------------------------------------------------
# parametric model class (Section 5.3): truncated Poisson curve Theta = {theta(mu)}
# ----------------------------------------------------------------------------
def poisson_curve(d, mu_grid):
    """theta(mu)_i ∝ mu^(i-1)/(i-1)!, i=1..d, for each mu in mu_grid. Returns (M, d)."""
    i = np.arange(d, dtype=float)
    from scipy.special import gammaln
    logp = i[None, :] * np.log(mu_grid[:, None]) - gammaln(i + 1)[None, :] - mu_grid[:, None]
    logp -= logp.max(-1, keepdims=True)
    p = np.exp(logp); return p / p.sum(-1, keepdims=True)

def kl_to_curve(z, Theta):
    """KL(z||theta(mu)) for z (K,d), Theta (M,d) -> (K,M)."""
    lz = np.where(z > 0, z * np.log(np.where(z > 0, z, 1.0)), 0.0).sum(-1)
    return lz[:, None] - z @ np.log(Theta).T

def decide_curve(nv, z, Theta, Cmin, method, x_iters=30, **kw):
    """
    Decisions when Theta is the parametric curve.  C: (X, M) costs on an x-grid is NOT used;
    we evaluate cost on the fly.  Cmin: (M,) optimal costs on the curve (for regret).
    method in {'soft_c','soft_r','hard_c','hard_r','plugin'}; returns x, value, feasible mask.
    """
    K = z.shape[0]; r, beta, alpha = kw.get('r'), kw.get('beta'), kw.get('alpha')
    KLm = kl_to_curve(z, Theta)                                        # (K, M)
    feas = np.ones(K, bool)
    if method == 'plugin':
        j = np.argmin(KLm, -1)
        G = lambda x: nv.cost(x, Theta[j])
    else:
        pen = linv(KLm - r, beta, alpha) if method.startswith('soft') else np.where(KLm <= r, 0.0, np.inf)
        if method.startswith('hard'):
            feas = np.isfinite(pen).any(-1)
            pen = np.where(feas[:, None], pen, 0.0)                    # dummy for infeasible paths
        shift = Cmin[None, :] if method.endswith('_r') else 0.0
        def G(x):
            cx = (nv.h(x)[:, None, :] * Theta[None, :, :]).sum(-1)     # (K, M)
            return (cx - shift - pen).max(-1)
    x, u = golden_min(G, np.zeros(K), np.ones(K), iters=x_iters)
    return x, u, feas


# ----------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------
def empirical_measures(rng, theta_paths, N, n_grid):
    """theta_paths: (K, d) source laws (one per path). Returns dict n -> (K, d) empirical measures."""
    K, d = theta_paths.shape
    out = {}
    draws = np.stack([rng.choice(d, size=N, p=theta_paths[k]) for k in range(K)])  # (K, N)
    for n in n_grid:
        out[n] = np.stack([np.bincount(draws[k, :n], minlength=d) for k in range(K)]) / n
    return out

def bump_demand(d, loc=0.55, scale=0.2):
    """Discretised normal demand distribution on {1..d} (near-uniform bump); loc/scale relative to d."""
    i = np.arange(1, d + 1)
    w = np.exp(-0.5 * ((i - loc * d) / (scale * d)) ** 2) + 0.2 / d
    return w / w.sum()


# ----------------------------------------------------------------------------
# finite-sample correction of the finite-n section (Sanov instance)
# ----------------------------------------------------------------------------
def log_types(n, d):
    """log of the method-of-types bound (n+1)^d used in the finite-n section."""
    return d * np.log(n + 1.0)

def log_C_exact(n, d):
    """log C_{n,d}, C_{n,d} = sum over types q of P_q(Z_n = q)  (exact constant in the Sanov bound
    P_theta(Z_n in C) <= C_{n,d} exp(-n inf_C KL(.||theta)), since P_theta(Z_n=q) = P_q(Z_n=q) e^{-n KL(q||theta)}).
    Computed by an O(d n^2) polynomial convolution: C_{n,d} = (n! e^n / n^n) [x^n] (sum_k k^k e^{-k}/k! x^k)^d."""
    from math import lgamma
    k = np.arange(n + 1)
    lg = np.where(k > 0, k * np.log(np.maximum(k, 1)) - k - np.array([lgamma(i + 1) for i in k]), 0.0)
    poly = np.array([1.0])
    for _ in range(d):
        poly = np.convolve(poly, np.exp(lg))[:n + 1]
    return lgamma(n + 1) + n - n * np.log(n) + np.log(poly[n])

def b_plus(n, d, r, exact=False):
    """b^+_n of the finite-n section (canonical m_n = log n): (a^+ + log(1 + n(log n + r + 1)))/n,
    with a^+ = d log(n+1) (paper) or a^+ = log C_{n,d} (exact constant)."""
    a = log_C_exact(n, d) if exact else log_types(n, d)
    return (a + np.log(1.0 + n * (np.log(n) + r + 1.0))) / n
