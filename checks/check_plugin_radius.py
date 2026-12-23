"""
check_plugin_radius.py -- robust plug-in in the limit n = infinity: radius 1e-9 (as computed in nv_core.decide)
against radius exactly 0 (Lemma D.1 (i) at w = z), appendix D.

Same laws, solver settings and competitor grid as the stored limit runs results/E2L_d8.npy and results/E2L_d50.npy,
so the radius-1e-9 decisions must reproduce the stored regrets exactly.

    Run from VS Code (Run button) or:  python checks/check_plugin_radius.py
    Output: checks/results/check_plugin_radius.txt   (about 20 min on a laptop; --quick: 2 laws per d, code check only)
"""
import os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import nv_core as nc

QUICK = "--quick" in sys.argv
R = 0.2                                                     # contamination radius of the robust newsvendor
N_LAWS = {8: 2, 50: 2} if QUICK else {8: 20, 50: 3}        # first laws of the stored limit runs
CFG = {8: dict(solver=nc.FULL, y=0), 50: dict(solver=nc.REDUCED, y=0)}     # as in nv_experiments.config, E2L
OUT = os.path.join(HERE, "results", "check_plugin_radius" + ("_quick" if QUICK else "") + ".txt")

def load(path):
    return np.load(path, allow_pickle=True).item()

lines = []
for d in (8, 50):
    L = load(os.path.join(ROOT, "results", f"E2L_d{d}.npy"))
    laws = np.asarray(L["laws"])[:N_LAWS[d]]
    stored = np.asarray(L["rplugin"]["regret"])[:N_LAWS[d]]
    saa = np.asarray(L["saa"]["regret"])[:N_LAWS[d]]
    nv = nc.Newsvendor(d); S = dict(nc.FULL); S.update(CFG[d]["solver"]); y = CFG[d]["y"]
    plug0 = lambda hh, zz: (hh * zz).sum(-1)                # radius 0: the only admissible w is z
    reg9, reg0 = [], []
    t0 = time.time()
    for l, th in enumerate(laws):
        NU = (1 - R) * th + R * np.eye(d); TH = np.tile(th, (d, 1))         # the d vertex sources of law l
        x9, _ = nc.decide(nv, NU, "rplugin", solver=CFG[d]["solver"], y_iters=y, R=R)
        G0 = lambda x: nc._regret_lift(nv, x, NU, lambda hh, zz: nc._rent_reduce(hh, zz, R, plug0, n_grid=S["s_grid"], iters=S["s_iters"]), y_iters=y)
        x0, _ = nc.golden_min(G0, np.zeros(d), np.ones(d), iters=S["x_iters"])
        reg9.append(nv.regret(x9, TH)); reg0.append(nv.regret(x0, TH))
        print(f"d={d} law {l+1}/{len(laws)} {time.time()-t0:.0f}s", flush=True)
    reg9 = np.array(reg9); reg0 = np.array(reg0)
    l9, l0 = reg9.max(1), reg0.max(1)
    lines += [f"d={d}: {len(laws)} laws x {d} sources, {time.time()-t0:.0f}s",
              f"  radius 1e-9 vs stored E2L regrets: max |diff| = {np.abs(reg9-stored).max():.3e}",
              f"  radius 0 vs radius 1e-9, per source: max |diff| = {np.abs(reg0-reg9).max():.3e}, mean |diff| = {np.abs(reg0-reg9).mean():.3e}",
              f"  LSM limit per law: max |diff| = {np.abs(l0-l9).max():.3e}; mean LSM (1e-3): 1e-9 {1e3*l9.mean():.4f}, 0 {1e3*l0.mean():.4f};"
              f" worst law: {1e3*l9.max():.4f} vs {1e3*l0.max():.4f}",
              f"  wins vs SAA: 1e-9 {np.mean(l9 < saa.max(1)-1e-9):.2f}, 0 {np.mean(l0 < saa.max(1)-1e-9):.2f}"]
    print("\n".join(lines[-5:]), flush=True)

os.makedirs(os.path.dirname(OUT), exist_ok=True)
open(OUT, "w").write("\n".join(lines) + "\n")
print("written:", OUT)
