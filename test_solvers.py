"""Verification of every batched solver against brute-force scipy optimisation (small d)."""
import numpy as np
from scipy.optimize import minimize, linprog
import nv_core as nc

rng = np.random.default_rng(1)
d = 5
def KL(z, th):
    m = z > 0
    return np.sum(z[m] * np.log(z[m] / th[m]))
def simplex_cons():
    return [{'type': 'eq', 'fun': lambda t: t.sum() - 1}]

def brute_max(obj, d, starts=30):
    best = -np.inf
    for _ in range(starts):
        t0 = rng.dirichlet(np.ones(d))
        res = minimize(lambda t: -obj(t), t0, bounds=[(1e-12, 1)] * d, constraints=simplex_cons(), method='SLSQP',
                       options={'maxiter': 500, 'ftol': 1e-13})
        if res.success or True:
            v = obj(res.x) if abs(res.x.sum() - 1) < 1e-6 else -np.inf
            best = max(best, v)
    return best

r, beta, alpha = 0.1, 2.0, 0.3
errs = {k: [] for k in ['soft', 'hard', 'rent_soft', 'rent_hard', 'kl', 'wass']}
for trial in range(6):
    h = rng.normal(size=d) * 2
    z = rng.dirichlet(np.ones(d) * 0.7)
    if trial % 2 == 0:
        z[rng.integers(d)] = 0; z /= z.sum()          # zeros in z: off-support mass matters
    # soft
    v = nc.ent_soft(h[None], z[None], r, beta, alpha)[0][0]
    vb = brute_max(lambda t: h @ t - nc.linv(KL(z, t) - r, beta, alpha), d)
    errs['soft'].append(v - vb)
    # hard
    v = nc.ent_hard(h[None], z[None], r)[0][0]
    def hard_b():
        best = -np.inf
        for _ in range(30):
            t0 = rng.dirichlet(np.ones(d))
            res = minimize(lambda t: -h @ t, t0, bounds=[(1e-12, 1)] * d, method='SLSQP',
                           constraints=simplex_cons() + [{'type': 'ineq', 'fun': lambda t: r - KL(z, t)}],
                           options={'maxiter': 500, 'ftol': 1e-13})
            if abs(res.x.sum() - 1) < 1e-6 and KL(z, res.x) <= r + 1e-7:
                best = max(best, h @ res.x)
        return best
    errs['hard'].append(v - hard_b())
    # rent soft: joint max over (theta, w), w = (1-R) theta + R nu
    R = 0.2
    v = nc.rent_soft(h[None], z[None], r, beta, alpha, R)[0]
    def rent_b(soft=True):
        best = -np.inf
        for _ in range(30):
            x0 = np.concatenate([rng.dirichlet(np.ones(d)), rng.dirichlet(np.ones(d))])
            def obj(x):
                th, nu = x[:d], x[d:]
                w = (1 - R) * th + R * nu
                return -(h @ th - nc.linv(KL(z, w) - r, beta, alpha)) if soft else -(h @ th)
            cons = [{'type': 'eq', 'fun': lambda x: x[:d].sum() - 1}, {'type': 'eq', 'fun': lambda x: x[d:].sum() - 1}]
            if not soft:
                cons.append({'type': 'ineq', 'fun': lambda x: r - KL(z, (1 - R) * x[:d] + R * x[d:])})
            res = minimize(obj, x0, bounds=[(1e-12, 1)] * (2 * d), constraints=cons, method='SLSQP',
                           options={'maxiter': 800, 'ftol': 1e-13})
            ok = abs(res.x[:d].sum() - 1) < 1e-6 and abs(res.x[d:].sum() - 1) < 1e-6
            if not soft:
                ok = ok and KL(z, (1 - R) * res.x[:d] + R * res.x[d:]) <= r + 1e-7
            if ok: best = max(best, -obj(res.x))
        return best
    errs['rent_soft'].append(v - rent_b(True))
    v = nc.rent_hard(h[None], z[None], r, R)[0]
    errs['rent_hard'].append(v - rent_b(False))
    # kl dro (forward KL(theta||z) <= eps): primal via scipy
    eps = 0.05
    v = nc.kl_dro(h[None], z[None], eps)[0]
    m = z > 0
    def klb():
        best = -np.inf
        for _ in range(30):
            t0 = rng.dirichlet(np.ones(m.sum()))
            res = minimize(lambda t: -h[m] @ t, t0, bounds=[(1e-12, 1)] * m.sum(), method='SLSQP',
                           constraints=[{'type': 'eq', 'fun': lambda t: t.sum() - 1},
                                        {'type': 'ineq', 'fun': lambda t: eps - np.sum(t * np.log(t / z[m]))}],
                           options={'maxiter': 500, 'ftol': 1e-13})
            if abs(res.x.sum() - 1) < 1e-6 and np.sum(res.x * np.log(res.x / z[m])) <= eps + 1e-7:
                best = max(best, h[m] @ res.x)
        return best
    errs['kl'].append(v - klb())
    # wasserstein: LP in transport plan
    v = nc.wass_dro(h[None], z[None], eps)[0]
    D = np.abs(np.arange(d)[:, None] - np.arange(d)[None, :]).astype(float)
    c = -np.tile(h, d)                       # pi_ij, objective sum_ij pi_ij h_j
    A_eq = np.kron(np.eye(d), np.ones(d)); b_eq = z
    A_ub = D.reshape(1, -1); b_ub = [eps]
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=(0, None))
    errs['wass'].append(v - (-res.fun))
for k, e in errs.items():
    print(f"{k:10s} max|err| = {np.max(np.abs(e)):.2e}   (errs: {np.array2string(np.array(e), precision=2)})")
