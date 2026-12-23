"""
nv_experiments.py -- ALL newsvendor computations behind Section 5 (numerics).  One file, one run.

    python nv_experiments.py                    run every experiment (about 6 days; checkpointed, safe to interrupt)
    python nv_experiments.py --only E3,E4_d8    run only the named experiments
    python nv_experiments.py --test             tiny version of everything (about 10 min) into results_test/: code check only
    python nv_experiments.py --list             print the experiments with their rough run times and stop

This file only COMPUTES and writes results/<name>.npy.  It draws no figure and formats no table:
    nv_figures.py   reads results/*.npy  ->  Images/*.pdf|png, results/table_*.tex, results/report_numbers.txt
    nv_gauss.py     the Gaussian control experiment (separate model, separate output folders)
    nv_core.py      the solvers (worst cases, decision rules)

MAP OF THIS FILE
    0. configuration      every constant of the paper in one place (rate, penalty, grids, sample sizes, seeds)
    1. helpers            statistics, law sampling, margins, tuning of the baselines, checkpointing
    2. rules              one table: name of a rule -> (solver method, parameters)
    3. experiments
         E1       scaling in the support size d, epistemic newsvendor              (fig_E1_scaling)
         E4_d8,   sensitivity in (beta, r) and consistency gap over laws           (fig_E4_sensitivity, fig_gap_beta)
         E4_d50
         FN       finite-sample rule X^+_n, both designs, d in {8, 50, 200}        (table_finite_n)
         E2_d8,   robust newsvendor with heterogeneous sources, finite n           (fig_E2_d8, fig_E2_d50, table_E2)
         E2_d50
         E2L_d8,  the same in the limit n = infinity (data = source law)           (table_E2)
         E2L_d50
         E3       first design of the model-class experiment                       (not in the paper; the paper uses E3b, nv_modelclass_tables.py)
         ACC      accuracy of the reduced solver settings used at d = 50           (text only)
         VX       are the vertex sources the worst sources?                        (text only)
         RT       run time per decision                                            (table_runtime)
    4. main

PRINCIPLES (the things to verify when reading)
    * Every rule sees exactly the same data: within an experiment the sample paths are drawn ONCE, before any rule is
      computed, and no rule consumes random numbers.  The random generator is used only in the functions paths_*().
    * The parameters of the soft and hard rules (rate r, penalty alpha, beta, contamination radius R) are the
      constants of section 0 and are the same in all experiments.  The only tuned quantities are the radii of the
      two DRO baselines, tuned on independent validation data from the same source (tune_radius).
    * Regret is evaluated exactly (expected cost under the true law minus its minimum); no test demand is simulated.
    * Nothing is dropped, clipped or re-run: every path of every rule enters the stored result, per path.
    * Fixed seeds; SEED_OFFSET != 0 gives an independent replication.
"""
import argparse, os, sys, time
import numpy as np
from scipy.stats import chi2
import nv_core as nc

# ======================================================================================================================
# 0. CONFIGURATION
# ======================================================================================================================
RATE = 0.1                                   # r: rate of the guarantee, all soft and hard rules
BETA0 = ALPHA0 = 1.0                         # default penalty ell_{alpha,beta}
R_CONT = 0.2                                 # contamination radius R of the sources (true and, by default, modelled)
DELTA = 0.05                                 # confidence level of the fixed-confidence finite-sample design
BETA_CERT = 17.02                            # certified slope: Lambda = p^2/(8 rho) = 17.0156 for p = 1.65, rho = 0.02
BETA_GAP = 3.16                              # beta = alpha of a supplementary FN run (not in the paper); the gap in fig_gap_beta vanishes there at d = 8
BETA_GRID = np.logspace(-1.5, 1.5, 13)       # beta grid of the gap and sensitivity figures (0.032 ... 31.6)
KL_MULTS = [0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0]                  # tuned KL-DRO radius      = c / n
W_MULTS = [0.0003, 0.001, 0.003, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5]      # tuned Wasserstein radius = c / sqrt(n)
SEED_OFFSET = 0                              # 0: seeds of the paper runs.  Any other integer: independent replication.

def config(test):
    """All sample sizes, numbers of paths/laws and seeds.  test=True: tiny sizes, only to check that the code runs."""
    C = {}
    C["E1"] = dict(seed=1, K=100, D=[8, 50, 200],
                   NG={8: [5, 10, 20, 50, 100, 200, 500, 1000, 2000], 50: [10, 20, 50, 100, 200, 500, 1000, 2000],
                       200: [20, 50, 100, 200, 500, 1000, 2000, 5000]},
                   block={8: 100, 50: 100, 200: 20})                    # paths per checkpoint block
    C["E4"] = {8: dict(seed=4, K=100, laws=200, NG=[20, 100], r_sens=[0.01, 0.1, 1.0], r_gap=[0.01, 0.5, 10.0], betas=BETA_GRID),
               50: dict(seed=450, K=100, laws=200, NG=[20, 100], r_sens=[0.01, 0.1, 1.0], r_gap=[0.01, 0.5, 10.0], betas=BETA_GRID)}
    C["FN"] = dict(D=[8, 50, 200], K={8: 200, 50: 200, 200: 100}, seed={8: 6, 50: None, 200: 2006},   # d = 50: see paths_FN
                   NG={8: [50, 100, 200, 400, 1000, 2000], 50: [50, 100, 200, 400, 1000, 2000], 200: [400, 1000, 2000, 5000]},
                   block={8: 200, 50: 50, 200: 20}, extra_betas=[BETA_GAP, BETA_CERT], extra_D=[8, 50])
    # robust experiments.  d = 8 uses the FULL solver settings, d = 50 the REDUCED ones (run time); see ACC.
    #   y_plain / y_robust: refinement steps of the regret competitor y for the non-robust / robust regret rules
    #                       (None = default 8; 0 = breakpoint grid only).
    #   solver_saa: settings for SAA.   block_laws: laws per checkpoint block; the DRO baselines are tuned per block.
    C["E2"] = {8: dict(seed=2, laws=16, paths=3, NG=[10, 50, 200, 1000, 2000], solver=nc.FULL, solver_saa=nc.FULL,
                       y_plain=None, y_robust=0, block_laws=16),
               50: dict(seed=250, laws=10, paths=3, NG=[10, 50, 200, 1000, 2000], solver=nc.REDUCED, solver_saa=nc.FULL,
                        y_plain=0, y_robust=0, block_laws=1)}
    C["E2L"] = {8: dict(seed=22, laws=100, solver=nc.FULL, solver_saa=nc.FULL, y_plain=None, y_robust=0),
                50: dict(seed=50, laws=30, solver=nc.REDUCED, solver_saa=nc.REDUCED, y_plain=0, y_robust=0)}
    C["E3"] = dict(seed=3, d=20, K=400, NG=[5, 10, 20, 50, 100, 200, 500, 1000, 2000], n_mu=400)
    C["ACC"] = dict(d=50, laws=[0, 1])
    C["VX"] = dict(seed=2026, d=8, laws=26, extra=16)
    C["RT"] = dict(seed=5, D=[8, 50, 200, 800])
    if test:
        C["E1"] = dict(seed=1, K=6, D=[8, 12], NG={8: [10, 50], 12: [20, 100]}, block={8: 6, 12: 4})
        for d in (8, 50): C["E4"][d].update(K=6, laws=6, betas=np.logspace(-1.5, 1.5, 4))
        C["E4"][12] = C["E4"].pop(50)
        C["FN"] = dict(D=[8, 12], K={8: 6, 12: 6}, seed={8: 6, 12: None}, NG={8: [50, 400], 12: [100, 400]}, block={8: 6, 12: 4},
                       extra_betas=[BETA_GAP, BETA_CERT], extra_D=[8])
        for d in (8, 50): C["E2"][d].update(laws=2, paths=1, NG=[10, 200]); C["E2L"][d].update(laws=2)
        C["E2"][8]["block_laws"] = 2
        C["E2"][12] = C["E2"].pop(50); C["E2L"][12] = C["E2L"].pop(50)
        C["E3"] = dict(seed=3, d=20, K=20, NG=[10, 200], n_mu=80)
        C["ACC"] = dict(d=12, laws=[0])
        C["VX"] = dict(seed=2026, d=8, laws=3, extra=4)
        C["RT"] = dict(seed=5, D=[8, 20])
    return C

RES = "results"            # set to "results_test" by --test
LOG = []

# ======================================================================================================================
# 1. HELPERS
# ======================================================================================================================
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.append(s)
    with open(f"{RES}/log.txt", "a") as f: f.write(s + "\n")

def rng_for(seed):
    """the only place where a random generator is created"""
    return np.random.default_rng(seed + SEED_OFFSET)

def stats(vals):
    vals = np.asarray(vals)
    return dict(mean=float(vals.mean()), q90=float(np.quantile(vals, 0.9)), sem=float(vals.std(ddof=1) / np.sqrt(len(vals))))

def draw_laws(rng, d, K):
    """K demand laws drawn uniformly from the simplex Delta_d (Dirichlet(1,...,1))."""
    return rng.dirichlet(np.ones(d), size=K)

def margin(nv, th):
    """Optimal breakpoint x_theta and its margin m_theta (eq_newsvendor_breakpoint): the smaller slack of the two
    inequalities P(D > x) <= (kappa + 2 rho x)/p <= P(D >= x).  m = 0 if the optimum is not a breakpoint."""
    d = nv.d; F = np.cumsum(th); best = (np.nan, 0.0)
    for i in range(d):
        x = (i + 1) / d; lev = (nv.kappa + 2 * nv.rho * x) / nv.p
        Pge = 1 - (F[i - 1] if i > 0 else 0.0); Pgt = 1 - F[i]
        if Pgt <= lev <= Pge: best = (x, min(Pge - lev, lev - Pgt))
    return best

def lambda_theta(nv, th):
    """law-specific consistency constant of the local-stability lemma (regret): min{p/(8 m_theta), p^2/(8 rho)}."""
    m = margin(nv, th)[1]; Lu = nv.p ** 2 / (8 * nv.rho)
    return min(nv.p / (8 * m), Lu) if m > 0 else Lu

def tune_radius(nv, method, z_tr, z_val, base, mults):
    """Tuning of a DRO baseline: the multiplier c of the radius c*base that minimises the average out-of-sample cost on
    an independent validation sample of the same size and from the same sources (one c for all paths passed in).
    This uses data the soft and hard rules never see; it favours the baseline."""
    best, best_c = np.inf, None
    for c in mults:
        x, _ = nc.decide(nv, z_tr, method, eps=c * base)
        v = nv.cost(x, z_val).mean()
        if v < best: best, best_c = v, c
    return best_c

class Store:
    """results/<name>.npy as a dict that is written to disk after every finished piece (checkpoint).
    If the file exists it is loaded and finished pieces are skipped: an interrupted run continues where it stopped."""
    def __init__(self, name):
        self.path = f"{RES}/{name}.npy"
        self.d = np.load(self.path, allow_pickle=True).item() if os.path.exists(self.path) else {}
        self.d.setdefault("partial", {})
    def save(self):
        tmp = self.path + ".tmp"
        with open(tmp, "wb") as f: np.save(f, self.d, allow_pickle=True)
        os.replace(tmp, self.path)                       # atomic: an interruption cannot leave a half-written file
    def check(self, key, value):
        """the checkpoint must belong to the same configuration (same laws / data); otherwise stop"""
        if key in self.d:
            assert np.shape(self.d[key]) == np.shape(value) and np.allclose(self.d[key], value), \
                f"{self.path} was produced with a different configuration: delete it and run again"
        else:
            self.d[key] = value

def in_blocks(S, key, n_rows, block, fn):
    """Compute fn(slice) -> (x, u) block by block of rows; every finished block is saved under S.d['partial'][key].
    Returns x, u for all rows.  The caller stores the final result and then removes the partial entry."""
    part = S.d["partial"].setdefault(key, {})
    for b in range(0, n_rows, block):
        if b in part: continue
        x, u = fn(slice(b, min(b + block, n_rows)))
        part[b] = (np.asarray(x), np.asarray(u)); S.save()
    return (np.concatenate([part[b][0] for b in sorted(part)]), np.concatenate([part[b][1] for b in sorted(part)]))

def done(S, key):
    S.d["partial"].pop(key, None); S.save()

# ======================================================================================================================
# 2. RULES:  name -> (method of nc.decide, parameters).  Fixed here, before anything is run.
# ======================================================================================================================
def soft(beta, alpha, **kw): return dict(r=RATE, beta=float(beta), alpha=float(alpha), **kw)
RULES = {
    "saa":      ("saa", {}),
    "hard_c":   ("hard_c", dict(r=RATE)),
    "hard_r":   ("hard_r", dict(r=RATE)),
    "soft_c1":  ("soft_c", soft(1, 1)),
    "soft_r1":  ("soft_r", soft(1, 1)),
    "soft_r5":  ("soft_r", soft(5, 5)),
    "soft_c17": ("soft_c", soft(BETA_CERT, BETA_CERT)),         # certified slope; not plotted, quoted in the text
    "soft_r17": ("soft_r", soft(BETA_CERT, BETA_CERT)),
    "rplugin":  ("rplugin", dict(R=R_CONT)),
    "rhard_c":  ("rhard_c", dict(r=RATE, R=R_CONT)),
    "rhard_r":  ("rhard_r", dict(r=RATE, R=R_CONT)),
    "rsoft_c":  ("rsoft_c", soft(1, 1, R=R_CONT)),
    "rsoft_r1": ("rsoft_r", soft(1, 1, R=R_CONT)),
    "rsoft_r5": ("rsoft_r", soft(5, 0.1, R=R_CONT)),
}
# baselines with a data-dependent radius: "kl_chi2" (chi^2 quantile), "kl_cv", "wass_cv" (tuned), see baseline()

def baseline(nv, name, z, zv, n):
    """decisions of the three DRO baselines; returns x, u, tuned multiplier (None for kl_chi2)"""
    if name == "kl_chi2":
        x, u = nc.decide(nv, z, "kl", eps=chi2.ppf(0.95, nv.d - 1) / (2 * n)); return x, u, None
    if name == "kl_cv":
        c = tune_radius(nv, "kl", z, zv, 1.0 / n, KL_MULTS); x, u = nc.decide(nv, z, "kl", eps=c / n); return x, u, c
    if name == "wass_cv":
        c = tune_radius(nv, "wass", z, zv, n ** -0.5, W_MULTS); x, u = nc.decide(nv, z, "wass", eps=c * n ** -0.5); return x, u, c
    raise ValueError(name)
BASELINES = ("kl_chi2", "kl_cv", "wass_cv")

# ======================================================================================================================
# 3. EXPERIMENTS
# ======================================================================================================================
# ---------------------------------------------------------------------------------------------------------------- E1
def paths_E1(cfg):
    """per d: K laws (one per path), training paths, validation paths (the latter only for tuning the baselines)"""
    rng = rng_for(cfg["seed"]); P = {}
    for d in cfg["D"]:
        TH = draw_laws(rng, d, cfg["K"]); NG = cfg["NG"][d]
        z_tr = nc.empirical_measures(rng, TH, max(NG), NG); z_va = nc.empirical_measures(rng, TH, max(NG), NG)
        P[d] = (TH, z_tr, z_va)
    return P

def run_E1(cfg):
    """Epistemic newsvendor: average regret at the law that generated the data, as a function of n, for d in D.
    Result: E1[d][rule][n] = {mean, q90, sem, reg (per path), x (per path)};  E1[d]["radius"][(rule, n)] = tuned c."""
    S = Store("E1"); P = paths_E1(cfg)
    rules = ["saa", "hard_c", "hard_r", "kl_chi2", "kl_cv", "wass_cv", "soft_c1", "soft_r1", "soft_r5", "soft_c17", "soft_r17"]
    for d in cfg["D"]:
        nv = nc.Newsvendor(d); TH, z_tr, z_va = P[d]; S.check(("laws", d), TH)
        out = S.d.setdefault(d, {}); out.setdefault("radius", {})
        for n in cfg["NG"][d]:
            z, zv = z_tr[n], z_va[n]
            for m in rules:
                if m == "soft_r17" and d >= 200: continue          # the certified regret rule was not run at d = 200
                if n in out.setdefault(m, {}): continue
                t0 = time.time(); key = (d, m, n)
                if m in BASELINES:                                 # tuned on all K paths jointly: one block
                    x, _, c = baseline(nv, m, z, zv, n)
                    if c is not None: out["radius"][(m, n)] = c
                else:
                    meth, kw = RULES[m]
                    x, _ = in_blocks(S, key, len(z), cfg["block"][d], lambda sl: nc.decide(nv, z[sl], meth, **kw))
                reg = nv.regret(x, TH)
                out[m][n] = dict(stats(reg), reg=reg, x=x); done(S, key)
                say(f"E1 d={d} n={n} {m:8s} regret={out[m][n]['mean']*1e3:9.4f}e-3  ({time.time()-t0:.0f}s)")

# ---------------------------------------------------------------------------------------------------------------- E4
def paths_E4(d, cfg):
    """sensitivity: K laws (one per path) and their paths; gap: a second, independent population of laws (no data).
    Returns the generator as well: the d = 50 finite-sample paths continue its stream (see paths_FN)."""
    rng = rng_for(cfg["seed"])
    TH = draw_laws(rng, d, cfg["K"]); Z = nc.empirical_measures(rng, TH, max(cfg["NG"]), cfg["NG"])
    TP = draw_laws(rng, d, cfg["laws"])
    return rng, TH, Z, TP

def run_E4(d, cfg):
    """(a) sensitivity: average regret of the soft rules as a function of beta (alpha = beta) for several r, n in NG.
       (b) consistency gap: regret of the soft rule when the data ARE the law (z = theta), over a population of laws.
    Result: E4[(n, g, r)] = mean regret per beta; E4[(n, g, r, "all")] = (betas x paths) regrets; E4[(n, "saa")];
            E4["gaps"][(g, r, which)], which in mean / q90 / frac_zero / certified / all;  margins, Lambda_theta."""
    S = Store(f"E4_d{d}"); nv = nc.Newsvendor(d); _, TH, Z, TP = paths_E4(d, cfg); betas = cfg["betas"]
    S.check("laws_sens", TH); S.check("laws_gap", TP); out = S.d
    for n in cfg["NG"]:
        for g in ["soft_c", "soft_r"]:
            for r in cfg["r_sens"]:
                if (n, g, r) in out: continue
                t0 = time.time()
                A = np.array([nv.regret(nc.decide(nv, Z[n], g, r=r, beta=b, alpha=b)[0], TH) for b in betas])     # (B, K)
                out[(n, g, r, "all")] = A; out[(n, g, r)] = [stats(a)["mean"] for a in A]; S.save()
                say(f"E4 d={d} sensitivity n={n} {g} r={r} done ({time.time()-t0:.0f}s)")
        if (n, "saa") not in out:
            reg = nv.regret(nc.decide(nv, Z[n], "saa")[0], TH); out[(n, "saa", "all")] = reg; out[(n, "saa")] = stats(reg)["mean"]; S.save()
    gaps = out.setdefault("gaps", {})
    Lam = np.array([lambda_theta(nv, th) for th in TP])
    for g in ["soft_c", "soft_r"]:
        for r in cfg["r_gap"]:
            if (g, r, "mean") in gaps: continue
            t0 = time.time()
            G = np.array([nv.regret(nc.decide(nv, TP, g, r=r, beta=b, alpha=b)[0], TP) for b in betas])           # (B, laws)
            gaps[(g, r, "all")] = G
            gaps[(g, r, "q90")] = np.quantile(G, 0.9, axis=1).tolist()
            gaps[(g, r, "frac_zero")] = (G < 1e-6).mean(1).tolist()                 # 1e-6: solver tolerance
            gaps[(g, r, "certified")] = [float(np.mean(b + np.exp(-b * r) >= Lam)) for b in betas]   # slope alpha + e^{-beta r}, alpha = beta
            gaps[(g, r, "mean")] = G.mean(1).tolist(); S.save()
            say(f"E4 d={d} gap g={g} r={r}: mean gap (e-3) {np.round(G.mean(1)*1e3, 4)} ({time.time()-t0:.0f}s)")
    out["betas"] = betas; out["margins"] = [margin(nv, th)[1] for th in TP]; out["Lambda_theta"] = Lam.tolist(); S.save()

# ---------------------------------------------------------------------------------------------------------------- FN
def paths_FN(d, cfg, C):
    """K laws (one per path) and their paths.  Seeds: d = 8 and d = 200 have their own; the d = 50 paths are the next
    draws of the generator of E4 at d = 50."""
    if cfg["seed"][d] is None: rng = paths_E4(d, C["E4"][d])[0]
    else: rng = rng_for(cfg["seed"][d])
    TH = draw_laws(rng, d, cfg["K"][d]); NG = cfg["NG"][d]
    return TH, nc.empirical_measures(rng, TH, max(NG), NG)

def run_FN(cfg, C):
    """Finite-sample rule.  Two designs for the rate: "r": r_n = RATE for every n;  "delta": r_n = log(1/DELTA)/n.
    Rules (g = Regret, penalty beta = alpha):
        saa         plug-in
        star        X^*   : soft rule with rate r_n                       (no finite-sample guarantee)
        plus_types  X^+_n : soft rule with rate r_n + b^+_n, b^+_n from the type count (n+1)^d     (only if b^+_n <= 1)
        plus_C      X^+_n : the same with b^+_n from C_{d,n}                                         (only if b^+_n <= 1)
        hard_C      classical finite-sample hard rule: radius r_n + log(C_{d,n})/n
    beta = 1 for every d and both designs; beta in extra_betas for d in extra_D, design "r" (text only).
    Result: FN[(d, design, n, rule, beta)] = {x, u, reg (per path), r_n, b (error term), rate (rate passed to the rule)}
            or None if the floor condition b^+_n <= 1 fails;  beta = None for saa and hard_C."""
    S = Store("FN"); res = S.d.setdefault("res", {})
    for d in cfg["D"]:
        nv = nc.Newsvendor(d); TH, Z = paths_FN(d, cfg, C); S.check(("laws", d), TH)
        for design in ["r", "delta"]:
            for n in cfg["NG"][d]:
                rn = RATE if design == "r" else np.log(1.0 / DELTA) / n
                bT, bC = float(nc.b_plus(n, d, rn)), float(nc.b_plus(n, d, rn, exact=True))
                jobs = [("saa", None, None, 0.0), ("hard_C", None, rn + nc.log_C_exact(n, d) / n, 0.0)]
                betas = [BETA0] + (cfg["extra_betas"] if (design == "r" and d in cfg["extra_D"]) else [])
                for beta in betas:
                    jobs += [("star", beta, rn, 0.0), ("plus_types", beta, rn + bT, bT), ("plus_C", beta, rn + bC, bC)]
                for rule, beta, rate, b in jobs:
                    key = (d, design, n, rule, beta)
                    if key in res: continue
                    if b > 1.0: res[key] = None; S.save(); continue          # floor condition violated: rule not defined
                    t0 = time.time(); z = Z[n]
                    if rule == "saa":      fn = lambda sl: nc.decide(nv, z[sl], "saa")
                    elif rule == "hard_C": fn = lambda sl: nc.decide(nv, z[sl], "hard_r", r=rate)
                    else:                  fn = lambda sl: nc.decide(nv, z[sl], "soft_r", r=rate, beta=beta, alpha=beta)
                    x, u = in_blocks(S, key, len(z), cfg["block"][d], fn)
                    reg = nv.regret(x, TH)
                    res[key] = dict(x=x, u=u, reg=reg, r_n=float(rn), b=float(b), rate=None if rate is None else float(rate)); done(S, key)
                    say(f"FN d={d} {design:5s} n={n:5d} {rule:10s} beta={beta}: regret {reg.mean()*1e3:.3f}e-3"
                        + ("" if rule == "saa" else f" certificate {u.mean():.4f} exceeded on {np.mean(reg > u):.3f} of paths") + f" ({time.time()-t0:.0f}s)")

# ---------------------------------------------------------------------------------------------------------------- E2
def robust_sources(rng, d, n_laws):
    """nominal laws theta_l (uniform on the simplex) and their d vertex sources (1-R) theta_l + R e_i.
    Returns LAWS (L, d), NU (L*d, d) with row l*d + i = source i of law l."""
    LAWS = draw_laws(rng, d, n_laws)
    NU = ((1 - R_CONT) * LAWS[:, None, :] + R_CONT * np.eye(d)[None]).reshape(n_laws * d, d)
    return LAWS, NU

def robust_decide(nv, name, z, cfg, zv=None, n=None, R_model=None):
    """decision of rule `name` in the robust experiments with the solver settings of cfg; returns x, tuned multiplier"""
    if name in BASELINES:
        x, _, c = baseline(nv, name, z, zv, n); return x, c
    meth, kw = RULES[name]
    if R_model is not None: kw = dict(kw, R=R_model)
    if meth == "saa": return nc.decide(nv, z, "saa", solver=cfg["solver_saa"])[0], None
    y = cfg["y_robust"] if meth.startswith("r") else cfg["y_plain"]
    return nc.decide(nv, z, meth, solver=cfg["solver"], y_iters=y, **kw)[0], None

E2_RULES = ["saa", "kl_cv", "wass_cv", "rplugin", "hard_c", "hard_r", "rhard_c", "rhard_r", "soft_r1", "rsoft_c", "rsoft_r1", "rsoft_r5"]

def run_E2(d, cfg):
    """Robust newsvendor, finite n.  L nominal laws; per law the d vertex sources; `paths` sample paths per source.
    Every rule sees the data of a source and is evaluated at the NOMINAL law of that source.
    R-misspecification: the soft RENT regret rule (beta = alpha = 1) with modelled radius R/2 and 2R, every n.
    Result: E2[rule][n] = {reg: (L, d, paths) regrets, x};  E2["Rmodel"][(n, R_model)] likewise;  E2["radius"]."""
    S = Store(f"E2_d{d}"); nv = nc.Newsvendor(d); rng = rng_for(cfg["seed"]); L, Kx, NG = cfg["laws"], cfg["paths"], cfg["NG"]
    LAWS, NU = robust_sources(rng, d, L)
    NU = np.repeat(NU, Kx, axis=0); TH = np.repeat(LAWS, d * Kx, axis=0)                 # one row per (law, source, path)
    z_tr = nc.empirical_measures(rng, NU, max(NG), NG); z_va = nc.empirical_measures(rng, NU, max(NG), NG)
    S.check("laws", LAWS); out = S.d; out["d"] = d; out.setdefault("Rmodel", {}); out.setdefault("radius", {})
    block = cfg["block_laws"] * d * Kx
    jobs = [(n, m, None) for n in NG for m in E2_RULES] + [(n, "rsoft_r1", Rm) for n in NG for Rm in (R_CONT / 2, 2 * R_CONT)]
    for n, m, Rm in jobs:
        target = out.setdefault(m, {}) if Rm is None else out["Rmodel"]; tkey = n if Rm is None else (n, Rm)
        if tkey in target: continue
        t0 = time.time(); key = (m, n, Rm); rad = {}
        def fn(sl):
            x, c = robust_decide(nv, m, z_tr[n][sl], cfg, zv=z_va[n][sl], n=n, R_model=Rm)
            if c is not None: out["radius"][(m, n, sl.start)] = c
            return x, np.zeros(len(x))
        x, _ = in_blocks(S, key, len(TH), block, fn)
        reg = nv.regret(x, TH).reshape(L, d, Kx)
        target[tkey] = dict(reg=reg, x=x); done(S, key)
        lsm = reg.mean(2).max(1)
        say(f"E2 d={d} n={n} {m:8s}" + (f" R_model={Rm}" if Rm else "") + f": largest source mean, mean over laws {lsm.mean()*1e3:7.2f}e-3, worst law {lsm.max()*1e3:7.2f}e-3; mean over all {reg.mean()*1e3:6.2f}e-3 ({time.time()-t0:.0f}s)")
    for n in NG: out["Rmodel"][(n, R_CONT)] = out["rsoft_r1"][n]                          # true radius = the rule itself
    S.save()

E2L_RULES = ["saa", "hard_c", "soft_c1", "rhard_c", "rsoft_c", "soft_r1", "hard_r", "rplugin", "rsoft_r1", "rsoft_r5", "rhard_r"]

def run_E2L(d, cfg):
    """Robust newsvendor in the limit n = infinity: the data of a source ARE its law (z = source law); deterministic.
    The tuned baselines are not computed (their radius vanishes with n, so their limit is SAA).
    Result: E2L[rule] = {x, regret: (L, d) regret at the nominal law per (law, source)};  laws, margins."""
    S = Store(f"E2L_d{d}"); nv = nc.Newsvendor(d); rng = rng_for(cfg["seed"]); L = cfg["laws"]
    LAWS, NU = robust_sources(rng, d, L); TH = np.repeat(LAWS, d, axis=0)
    S.check("laws", LAWS); out = S.d; out["d"] = d; out["margins"] = [margin(nv, th)[1] for th in LAWS]
    for m in E2L_RULES:
        if m in out: continue
        t0 = time.time()
        x, _ = in_blocks(S, m, len(NU), d, lambda sl: (robust_decide(nv, m, NU[sl], cfg)[0], np.zeros(sl.stop - sl.start)))   # block = one law
        reg = nv.regret(x, TH).reshape(L, d)
        out[m] = dict(x=x, regret=reg); done(S, m)
        say(f"E2L d={d} {m:8s}: largest source regret, mean over laws {reg.max(1).mean()*1e3:7.2f}e-3, worst law {reg.max(1).max()*1e3:7.2f}e-3; mean over all {reg.mean()*1e3:6.2f}e-3 ({time.time()-t0:.0f}s)")

# ---------------------------------------------------------------------------------------------------------------- ACC
def run_ACC(cfg, C):
    """What do the REDUCED solver settings of the d = 50 robust experiments cost?  Recomputes the limit decisions of
    the first laws of E2L_d50 with the FULL settings (and y refinement) for the three robust regret rules.
    Result: ACC[rule] = list over laws of {full, reduced: regret per source}."""
    d = cfg["d"]; S = Store("ACC"); L = Store(f"E2L_d{d}").d
    if any(m not in L for m in ("rplugin", "rhard_r", "rsoft_r1")):
        say("ACC skipped: run E2L_d%d first" % d); return
    nv = nc.Newsvendor(d)
    for m in ["rplugin", "rhard_r", "rsoft_r1"]:
        if m in S.d: continue
        rows = []
        for l in cfg["laws"]:
            t0 = time.time(); th = np.asarray(L["laws"])[l]; NU = (1 - R_CONT) * th + R_CONT * np.eye(d); TH = np.tile(th, (d, 1))
            meth, kw = RULES[m]; x, _ = nc.decide(nv, NU, meth, **kw)                     # FULL settings, default y refinement
            reg = nv.regret(x, TH); red = np.asarray(L[m]["regret"])[l]
            rows.append(dict(full=reg, reduced=red))
            say(f"ACC {m} law {l+1}: largest source regret full {reg.max()*1e3:.4f}e-3, reduced {red.max()*1e3:.4f}e-3; max |difference| over sources {np.max(np.abs(reg-red))*1e3:.5f}e-3 ({time.time()-t0:.0f}s)")
        S.d[m] = rows; S.save()

# ---------------------------------------------------------------------------------------------------------------- VX
def run_VX(cfg):
    """Is the worst source of a law one of the d vertex sources?  d = 8, limits (z = source law), per law the d vertex
    sources plus `extra` random sources (1-R) theta + R eta, eta ~ Dirichlet(0.3,...,0.3).
    Result: VX[rule] = (laws, d + extra) regrets at the nominal law; columns 0..d-1 are the vertices."""
    S = Store("VX"); d = cfg["d"]; nv = nc.Newsvendor(d); rng = rng_for(cfg["seed"]); L, E = cfg["laws"], cfg["extra"]
    LAWS = draw_laws(rng, d, L); ETA = rng.dirichlet(0.3 * np.ones(d), size=(L, E))
    SRC = np.concatenate([np.repeat(np.eye(d)[None], L, axis=0), ETA], axis=1)            # contamination directions
    NU = ((1 - R_CONT) * LAWS[:, None, :] + R_CONT * SRC).reshape(L * (d + E), d); TH = np.repeat(LAWS, d + E, axis=0)
    S.check("laws", LAWS); S.d["d"] = d; c8 = dict(solver=nc.FULL, solver_saa=nc.FULL, y_plain=None, y_robust=0)
    for m in ["saa", "soft_r1", "hard_r", "rplugin", "rhard_r", "rsoft_r1", "rsoft_r5"]:
        if m in S.d: continue
        x, _ = robust_decide(nv, m, NU, c8); reg = nv.regret(x, TH).reshape(L, d + E); S.d[m] = reg; S.save()
        say(f"VX {m:8s}: worst source is a vertex for {int(np.sum(reg[:, :d].max(1) >= reg.max(1) - 1e-12))} of {L} laws")

# ---------------------------------------------------------------------------------------------------------------- E3
def run_E3(cfg):
    """Parametric model class Theta = truncated Poisson curve, d = 20: how often is the hard set empty, certificates,
    regret; a well-specified law (on the curve) and a misspecified one (mixture of two curve points).
    Result: see nv_figures.plot_E3."""
    S = Store("E3")
    if "cases" in S.d: return
    rng = rng_for(cfg["seed"]); d = cfg["d"]; nv = nc.Newsvendor(d); K, NG = cfg["K"], cfg["NG"]
    mu = np.exp(np.linspace(np.log(0.3), np.log(18.0), cfg["n_mu"]))
    Theta = nc.poisson_curve(d, mu); Cmin = nv.optimal_cost(Theta)
    th_well = nc.poisson_curve(d, np.array([7.0]))[0]
    th_mis = 0.5 * nc.poisson_curve(d, np.array([3.0]))[0] + 0.5 * nc.poisson_curve(d, np.array([11.0]))[0]
    R_inf = nc.kl_to_curve(th_mis[None], Theta).min()             # distance of the misspecified law to the model class
    r_list = [0.5 * R_inf, 2.0 * R_inf]; beta = alpha = BETA0
    out = dict(R_inf=float(R_inf), r_list=r_list, cases={})
    for case, th in [("well specified", th_well), ("misspecified", th_mis)]:
        TH = np.tile(th, (K, 1)); Z = nc.empirical_measures(rng, TH, max(NG), NG)
        res = {n: {} for n in NG}
        for n in NG:
            z = Z[n]; Rz = nc.kl_to_curve(z, Theta).min(-1)
            xp, _, _ = nc.decide_curve(nv, z, Theta, Cmin, "plugin")
            for r in r_list:
                res[n][("illposed", r)] = float((Rz > r).mean())
                xs, us, _ = nc.decide_curve(nv, z, Theta, Cmin, "soft_c", r=r, beta=beta, alpha=alpha)
                xh, uh, feas = nc.decide_curve(nv, z, Theta, Cmin, "hard_c", r=r, beta=beta, alpha=alpha)
                xsr, _, _ = nc.decide_curve(nv, z, Theta, Cmin, "soft_r", r=r, beta=beta, alpha=alpha)
                xhr, _, feas_r = nc.decide_curve(nv, z, Theta, Cmin, "hard_r", r=r, beta=beta, alpha=alpha)
                res[n][("cert_soft", r)] = float(np.median(us))
                res[n][("cert_hard", r)] = float(np.median(uh[feas])) if feas.any() else np.nan      # over paths with a non-empty set
                res[n][("reg_soft_r", r)] = stats(nv.regret(xsr, TH))
                res[n][("reg_hard_r", r)] = stats(nv.regret(xhr[feas_r], TH[feas_r])) if feas_r.sum() > 1 else None
                res[n][("reg_hard_r_fb", r)] = stats(nv.regret(np.where(feas_r, xhr, xp), TH))       # hard rule; plug-in where its set is empty
            xsaa, _ = nc.decide(nv, z, "saa")
            res[n]["reg_plugin"] = stats(nv.regret(xp, TH)); res[n]["reg_saa"] = stats(nv.regret(xsaa, TH))
            res[n]["true_cost"] = float(nv.optimal_cost(th[None])[0])
            say(f"E3 {case} n={n}: hard set empty {[res[n][('illposed', r)] for r in r_list]}; regret soft {res[n][('reg_soft_r', r_list[0])]['mean']:.5f} plug-in {res[n]['reg_plugin']['mean']:.5f} SAA {res[n]['reg_saa']['mean']:.5f}")
        out["cases"][case] = res
    S.d.update(out); S.save()

# ---------------------------------------------------------------------------------------------------------------- RT
def run_RT(cfg):
    """Wall-clock time per decision (n = 100), one path and 50 paths batched.  Timings depend on the machine and are
    not reproducible number by number.  Result: RT["rows"] = [{"d": d, (method, K): seconds per decision}]."""
    S = Store("RT")
    if "rows" in S.d: return
    rng = rng_for(cfg["seed"]); rows = []
    for d in cfg["D"]:
        nv = nc.Newsvendor(d); row = {"d": d}
        for K in [1, 50]:
            z = nc.empirical_measures(rng, draw_laws(rng, d, K), 100, [100])[100]
            for m, kw in [("saa", {}), ("hard_c", dict(r=RATE)), ("soft_c", soft(1, 1)), ("hard_r", dict(r=RATE)), ("soft_r", soft(1, 1)),
                          ("kl", dict(eps=0.05)), ("wass", dict(eps=0.02))]:
                if m in ("soft_r", "hard_r") and d > 50 and K > 1: row[(m, K)] = np.nan; continue      # not run (slow)
                if m == "wass" and d > 200 and K > 1: row[(m, K)] = np.nan; continue
                t0 = time.time(); nc.decide(nv, z, m, **kw); row[(m, K)] = (time.time() - t0) / K
            say(f"RT d={d} K={K} done")
        rows.append(row)
    S.d["rows"] = rows; S.save()

# ======================================================================================================================
# 4. MAIN
# ======================================================================================================================
def experiments(C):
    """name -> (function, rough run time of the full run on a laptop, single core)"""
    dd = sorted(C["E2"]); d_lo, d_hi = dd[0], dd[-1]                    # 8 and 50 (12 in the test)
    return {
        "E3":            (lambda: run_E3(C["E3"]), "1 min"),
        "RT":            (lambda: run_RT(C["RT"]), "5 min"),
        f"E4_d{d_lo}":   (lambda: run_E4(d_lo, C["E4"][d_lo]), "20 min"),
        "VX":            (lambda: run_VX(C["VX"]), "30 min"),
        f"E2L_d{d_lo}":  (lambda: run_E2L(d_lo, C["E2L"][d_lo]), "1 h"),
        f"E2_d{d_lo}":   (lambda: run_E2(d_lo, C["E2"][d_lo]), "3 h"),
        "E1":            (lambda: run_E1(C["E1"]), "9 h"),
        f"E4_d{d_hi}":   (lambda: run_E4(d_hi, C["E4"][d_hi]), "5 h"),
        "FN":            (lambda: run_FN(C["FN"], C), "11 h"),
        f"E2L_d{d_hi}":  (lambda: run_E2L(d_hi, C["E2L"][d_hi]), "20 h"),
        "ACC":           (lambda: run_ACC(C["ACC"], C), "1.5 h"),
        f"E2_d{d_hi}":   (lambda: run_E2(d_hi, C["E2"][d_hi]), "3 days"),
    }

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="comma-separated experiment names, e.g. E3,E4_d8")
    ap.add_argument("--test", action="store_true", help="tiny sizes into results_test/ (code check only)")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.test: RES = "results_test"
    os.makedirs(RES, exist_ok=True)
    C = config(a.test); EXP = experiments(C)
    if a.list:
        for k, (_, t) in EXP.items(): print(f"  {k:9s} about {t}")
        raise SystemExit
    todo = list(EXP) if a.only is None else a.only.split(",")
    assert all(k in EXP for k in todo), f"unknown experiment; choose from {list(EXP)}"
    say(f"=== nv_experiments.py started {time.strftime('%Y-%m-%d %H:%M')}; experiments: {', '.join(todo)}; SEED_OFFSET = {SEED_OFFSET}; folder {RES}/")
    for k in todo:
        t0 = time.time(); EXP[k][0](); say(f"=== {k} finished ({(time.time()-t0)/60:.1f} min in this call)")
    say("=== all requested experiments finished.  Next: python nv_figures.py")
