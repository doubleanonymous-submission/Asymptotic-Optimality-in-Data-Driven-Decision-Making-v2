"""
check_grid_reduced_settings.py -- robust newsvendor, d = 50, finite n (appendix D).

At d = 50 the robust regret rules are computed with the reduced solver settings (nc.REDUCED) and with the competing
decision y on the grid {0, 1/d, ..., 1} only.  This script recomputes them on the same data with the full settings
(nc.FULL) and the default refinement of y beyond the grid, and compares the regrets at the nominal law:
    A = as in the paper   (solver REDUCED, y_iters = 0)
    C = full              (solver FULL, default y refinement)
Paired per path, so there is no sampling noise in A - C.

    Run from VS Code (Run button) or:  python checks/check_grid_reduced_settings.py
    Output: checks/results/check_grid_reduced_settings.txt   (several hours on a laptop; --quick: code check only)
"""
import os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import nv_core as nc

QUICK = "--quick" in sys.argv
R, RATE, d = 0.2, 0.1, 50
N_LAWS = 2 if QUICK else 10          # nominal laws, drawn uniformly from the simplex
PER = 1 if QUICK else 3              # random vertex sources per law, one path each
NS = [50] if QUICK else [50, 1000]   # sample sizes; each n has its own seed 1512 + n
RULES = {"rsoft_r1": ("rsoft_r", dict(r=RATE, beta=1.0, alpha=1.0, R=R)),
         "rhard_r":  ("rhard_r", dict(r=RATE, R=R)),
         "rplugin":  ("rplugin", dict(R=R))}
OUT = os.path.join(HERE, "results", "check_grid_reduced_settings" + ("_quick" if QUICK else "") + ".txt")

nv = nc.Newsvendor(d); lines = []
for n in NS:
    rng = np.random.default_rng(1512 + n)
    laws = rng.dirichlet(np.ones(d), size=N_LAWS)
    Z, TH = [], []
    for th in laws:
        V = rng.choice(d, size=PER, replace=False); NU = (1 - R) * th + R * np.eye(d)[V]
        Z.append(np.array([rng.multinomial(n, nu) / n for nu in NU])); TH.append(np.tile(th, (PER, 1)))
    Z = np.concatenate(Z); TH = np.concatenate(TH)
    xs, _ = nc.decide(nv, Z, "saa"); saa = nv.regret(xs, TH)
    lines += [f"d={d}, {N_LAWS} laws x {PER} random vertex sources x 1 path; regrets in 1e-3", f"n={n}: SAA mean {1e3*saa.mean():.3f}"]
    for m, (meth, kw) in RULES.items():
        t0 = time.time(); xa, _ = nc.decide(nv, Z, meth, solver=nc.REDUCED, y_iters=0, **kw); ta = time.time() - t0
        t0 = time.time(); xc, _ = nc.decide(nv, Z, meth, **kw); tc = time.time() - t0
        a, c = nv.regret(xa, TH), nv.regret(xc, TH)
        print(f"n={n} {m}: A {ta:.0f}s, C {tc:.0f}s", flush=True)
        lines.append(f"  {m:8s}: mean A {1e3*a.mean():.3f}  C {1e3*c.mean():.3f}  mean(A-C) {1e3*(a-c).mean():+.4f}  max|A-C| {1e3*np.abs(a-c).max():.4f}"
                     f"  #paths A<C {int((a < c - 1e-12).sum())}, A>C {int((a > c + 1e-12).sum())} of {a.size}")
    print("\n".join(lines[-len(RULES)-2:]), flush=True)

os.makedirs(os.path.dirname(OUT), exist_ok=True)
open(OUT, "w").write("\n".join(lines) + "\n")
print("written:", OUT)
