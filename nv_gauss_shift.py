"""
nv_gauss_shift.py -- Gaussian two-asset problem with a biased source: the data overstate the mean of asset 1
(Section 5.4; the second setting in which the source law differs from the nominal law, the first being the robust newsvendor).
Self-contained like nv_gauss.py (imports its model): computes, then draws its figure and writes its report.

    python nv_gauss_shift.py              compute (about 3 min) -> gauss_shift_results/E7.npy, then figure and report
    python nv_gauss_shift.py --figures    only redraw gauss_shift_images/fig_E7_gauss_shift.pdf|png, rewrite the report and
                                          gauss_shift_results/table_E7_gauss_shift.tex
    python nv_gauss_shift.py --test       tiny sizes into gauss_shift_results_test/ (code check, 20 s)

MODEL.  As in nv_gauss.py; regret is evaluated at the nominal mean theta.  The data are drawn from a source with mean
nu = theta + t e_1, t in [0, R] unknown (the historical record of asset 1 is too optimistic by at most R).
Robust rate function:  I^R_theta(z) = min_{0 <= t <= R} I_{theta + t e_1}(z).

WORST CASES (Lemma D.2 (ii)).  Every robust rule is the non-robust rule of nv_gauss.py plus the term R max(0, -a_1),
i.e. R x for g = c and R max(0, x - y) for g = Regret.  The robust plug-in is the hard robust regret rule with r = 0;
in the interior it is the plug-in at z - (R/2) e_1.  Phi is tabulated once per penalty and interpolated; the report
states the largest deviation from the direct evaluation.

EVALUATION (as in the robust newsvendor).  N_LAWS nominal means theta; for each, J sources t_j = R j/(J-1) and P paths
per source.  Per law: mean-source and largest-source regret (expectation = average over the P paths; n = inf: z = nu).
Reported: averages over laws with standard errors, paired differences to SAA, share of laws on which a rule beats SAA,
the limit profile t -> regret, and certificates.

MAP:  1. configuration   2. rules   3. experiment (compute)   4. figure and report (read only)
"""
import os, sys, time
import numpy as np
import nv_core as nc
import nv_gauss as ng                      # model (cost, regret, x_opt, v, SIG, QDIR, LAM_MAX), Phi (direct), s_star

TEST = "--test" in sys.argv
RES = "gauss_shift_results_test" if TEST else "gauss_shift_results"
IMG = "gauss_shift_images_test" if TEST else "gauss_shift_images"

# ---------------------------------------------------------------------------------------------------------- 1. configuration
RATE = 0.1                                 # r, as everywhere
R_SHIFT = 0.15                             # R: largest overstatement of the mean of asset 1 in the data
NG = [10, 200] if TEST else [10, 20, 50, 100, 200, 500, 1000, 2000]
N_LAWS = 6 if TEST else 100                # nominal means theta ~ uniform on [-0.1, 0.1]^2 as in nv_gauss.py (x_theta in [0.1, 0.9])
J = 3 if TEST else 5                       # sources per law: t = 0, R/(J-1), ..., R
P = 4 if TEST else 20                      # sample paths per (law, source)
SEED = 77
# rule -> (method, beta, alpha, plotted).  Fixed before the run.  Prefix r = robust (uses R); the others ignore the source.
RULES = {
    "saa":       ("saa", None, None, True),            # plug-in at the empirical mean
    "soft_r1":   ("soft_r", 1.0, 1.0, True),            # non-robust soft regret rule (ignores the source)
    "rplugin":   ("rplugin", None, None, True),         # robust plug-in: hard robust regret rule with r = 0
    "rhard_r":   ("rhard_r", None, None, True),
    "rhard_c":   ("rhard_c", None, None, True),
    "rsoft_r1":  ("rsoft_r", 1.0, 1.0, True),           # default penalty
    "rsoft_ra":  ("rsoft_r", 5.0, 0.1, True),           # small linear part, as in the robust newsvendor
    "rsoft_r4":  ("rsoft_r", 4.35, 4.35, True),         # slope certified in the non-robust model (nv_gauss.py)
    "rsoft_c1":  ("rsoft_c", 1.0, 1.0, True),
}

# ---------------------------------------------------------------------------------------------------------- 2. rules
B_GRID = np.linspace(0.0, 1.3, 2601)       # b = |Sigma^{1/2} a| <= sqrt(1.5) = 1.2247 for both objectives
_TAB = {}
def Phi(b, r, beta, alpha, hard=False):
    """Phi(b) of nv_gauss.py, tabulated on B_GRID and interpolated linearly (hard: closed form b sqrt(2 r))."""
    if hard: return np.asarray(b) * np.sqrt(2 * r)
    key = (r, beta, alpha)
    if key not in _TAB: _TAB[key] = ng.Phi(B_GRID, r, beta, alpha, iters=60)
    return np.interp(b, B_GRID, _TAB[key])

def G(x, z, method, r, beta, alpha, R, yg):
    """objective of the rule at decisions x (K,), data z (K,2).  yg: grid of the competitor y for the regret objectives."""
    if method == "saa": return ng.cost(x, z)
    robust = method.startswith("r"); m = method[1:] if robust else method; Rr = R if robust else 0.0
    if m == "plugin": hard, rr = True, 0.0; m = "hard_r"
    else: hard, rr = m.startswith("hard"), r
    if m.endswith("_c"):
        return ng.cost(x, z) + Phi(np.sqrt(ng.v(x)), rr, beta, alpha, hard) + Rr * x
    xx = x[:, None]; zz = z[:, None, :]
    val = lambda y, xa, za: (ng.cost(xa, za) - ng.cost(y, za)) + Phi(np.abs(xa - y) * ng.QDIR, rr, beta, alpha, hard) + Rr * np.maximum(0.0, xa - y)
    vals = val(yg[None, :], xx, zz); j = np.argmax(vals, axis=1); h = yg[1] - yg[0]
    lo = np.clip(yg[j] - h, 0, 1); hi = np.clip(yg[j] + h, 0, 1)
    _, vref = nc.golden_min(lambda y: -val(y, x, z), lo, hi, iters=12)
    return np.maximum(vals.max(1), -vref)

YG = np.linspace(0, 1, 201)
def decide(z, name, R=None):
    """decisions x (K,) and certificates u (K,) of the named rule at the data z (K, 2)"""
    meth, beta, alpha, _ = RULES[name]; R = R_SHIFT if R is None else R
    x, u = nc.golden_min(lambda x: G(x, z, meth, RATE, beta or 1.0, alpha or 1.0, R, YG), np.zeros(len(z)), np.ones(len(z)), iters=30)
    return x, u

# ---------------------------------------------------------------------------------------------------------- 3. experiment
def compute():
    """Result gauss_shift_results/E7.npy:
         lim[name]      (laws, J)  regret at theta of the decision at z = nu_j           (n = infinity)
         reg[(name, n)] (laws, J)  expected regret at theta, data from source j          (average over P paths)
         cert[(name, n)] dict(mean, exc): mean certificate, share of paths with regret > certificate
         profile[name]  (laws, T)  limit regret along t in [0, R] on a fine grid (for the figure)
         phi_table_error: largest |table - direct| of Phi over random b, per penalty"""
    os.makedirs(RES, exist_ok=True)
    rng = np.random.default_rng(SEED)                                   # the only randomness: laws and data, drawn once
    TH = rng.uniform(-0.1, 0.1, size=(N_LAWS, 2)); ts = R_SHIFT * np.arange(J) / (J - 1)
    e1 = np.array([1.0, 0.0]); NU = TH[:, None, :] + ts[None, :, None] * e1            # (laws, J, 2) source means
    X = rng.multivariate_normal(np.zeros(2), ng.SIG, size=(N_LAWS, J, P, max(NG)))      # centred returns
    out = dict(NG=NG, rate=RATE, R=R_SHIFT, rules=RULES, ts=ts, laws=TH, P=P, lim={}, reg={}, cert={}, profile={}, phi_table_error={}, box_slack={})
    bt = rng.uniform(0, 1.3, 2000)
    for name, (meth, beta, alpha, _) in RULES.items():
        if beta is not None: out["phi_table_error"][(beta, alpha)] = float(np.abs(Phi(bt, RATE, beta, alpha) - ng.Phi(bt, RATE, beta, alpha, iters=60)).max())
    tf = np.linspace(0, R_SHIFT, 31); out["t_fine"] = tf
    THr = np.repeat(TH[:, None, :], J, 1).reshape(-1, 2); THp = np.repeat(THr[:, None, :], P, 1).reshape(-1, 2)
    for name in RULES:
        t0 = time.time(); meth, beta, alpha, _ = RULES[name]
        out["lim"][name] = ng.regret(decide(NU.reshape(-1, 2), name)[0], THr).reshape(N_LAWS, J)
        zf = (TH[:, None, :] + tf[None, :, None] * e1).reshape(-1, 2)
        out["profile"][name] = ng.regret(decide(zf, name)[0], np.repeat(TH, len(tf), 0)).reshape(N_LAWS, len(tf))
        for n in NG:
            Z = (NU[:, :, None, :] + X[:, :, :, :n, :].mean(3)).reshape(-1, 2)          # (laws*J*P, 2) empirical means
            x, u = decide(Z, name); reg = ng.regret(x, THp)
            out["reg"][(name, n)] = reg.reshape(N_LAWS, J, P).mean(2)
            out["cert"][(name, n)] = dict(mean=float(u.mean()), exc=float((reg > u).mean()))
            if meth != "saa":                                                           # the box Theta = [-3,3]^2 must not bind
                hard = "hard" in meth or "plugin" in meth; bmax = ng.QDIR if not meth.endswith("_c") else 1.0
                s = 0.0 if "plugin" in meth else ng.s_star(bmax, RATE, beta or 1.0, alpha or 1.0, hard=hard)
                out["box_slack"][(name, n)] = float(3.0 - np.abs(Z).max() - s * np.sqrt(ng.LAM_MAX) - R_SHIFT)
        lsm = lambda a: a.max(1).mean()
        print(f"{name:9s} largest-source regret (e-3): " + " ".join(f"n={n}:{lsm(out['reg'][(name, n)])*1e3:7.3f}" for n in NG) + f" inf:{lsm(out['lim'][name])*1e3:7.3f}  ({time.time()-t0:.0f}s)", flush=True)
    np.save(f"{RES}/E7.npy", out, allow_pickle=True)

# ---------------------------------------------------------------------------------------------------------- 4. figure, report
STYLE = {"saa": ("SAA", "tab:red", "-", "o"), "soft_r1": (r"soft, $g=\mathsf{Regret}$, non-robust", "tab:gray", ":", "D"),
         "rplugin": ("robust plug-in", "tab:blue", "-", "^"), "rhard_r": (r"hard robust, $g=\mathsf{Regret}$", "black", "-", "s"),
         "rhard_c": ("hard robust, $g=c$", "black", "--", "s"), "rsoft_r1": (r"soft robust, $g=\mathsf{Regret}$, $\beta=\alpha=1$", "tab:green", "-", "D"),
         "rsoft_ra": (r"soft robust, $g=\mathsf{Regret}$, $\beta=5$, $\alpha=0.1$", "tab:pink", "-", "X"),
         "rsoft_r4": (r"soft robust, $g=\mathsf{Regret}$, $\beta=\alpha=4.35$", "tab:olive", "-", "d"),
         "rsoft_c1": (r"soft robust, $g=c$, $\beta=\alpha=1$", "tab:purple", "--", "D")}

def figure(out):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.grid": True, "grid.alpha": 0.3, "legend.fontsize": 7, "figure.dpi": 150, "lines.linewidth": 1.2, "lines.markersize": 3})
    os.makedirs(IMG, exist_ok=True); ns = out["NG"]; fig, axes = plt.subplots(1, 3, figsize=(8.4, 3.5))
    for m in [k for k in out["rules"] if out["rules"][k][3]]:
        lab, col, ls, mk = STYLE[m]
        for ax, f in [(axes[0], lambda a: a.max(1)), (axes[1], lambda a: a.mean(1))]:
            y = [f(out["reg"][(m, n)]) for n in ns]
            ax.errorbar(ns, [v.mean() for v in y], yerr=[v.std(ddof=1) / np.sqrt(len(v)) for v in y], color=col, ls=ls, marker=mk, label=lab, capsize=1.5, elinewidth=0.6)
            ax.plot([ns[-1] * 2.2], [f(out["lim"][m]).mean()], color=col, marker=mk, ls="none", mfc="none")
        axes[2].plot(out["t_fine"], out["profile"][m].mean(0), color=col, ls=ls, label=lab)
    for ax, ttl in [(axes[0], "largest-source regret"), (axes[1], "mean-source regret")]:
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("sample size $n$ (open markers: $n=\\infty$)"); ax.set_title(ttl, fontsize=8)
    axes[2].set_yscale("symlog", linthresh=1e-3); axes[2].set_xlabel("overstatement $t$ of the source"); axes[2].set_title("regret at $n=\\infty$, average over laws", fontsize=8)
    h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=3, fontsize=6.5, frameon=False)
    fig.tight_layout(rect=[0, 0.17, 1, 1]); fig.savefig(f"{IMG}/fig_E7_gauss_shift.pdf"); fig.savefig(f"{IMG}/fig_E7_gauss_shift.png", dpi=200); plt.close(fig)

def report(out):
    """plain-text list of every number that can be quoted from this experiment (regrets in units of 1e-3)"""
    L = []; A = L.append; ns = out["NG"]; rules = out["rules"]; R = out["R"]; nl = len(out["laws"])
    se = lambda v: v.std(ddof=1) / np.sqrt(len(v))
    A("GAUSSIAN TWO-ASSET PROBLEM WITH A HETEROGENEOUS SOURCE -- numbers for the text (regrets in units of 1e-3)")
    A(f"R = {R}, r = {out['rate']}; {nl} laws x {len(out['ts'])} sources (t = {np.round(out['ts'], 4).tolist()}) x {out['P']} paths; regret evaluated at the nominal mean")
    A(f"closed forms at n = inf while no decision is clipped to [0,1]: SAA regret t^2/(6 rho) = {1/(6*ng.RHO):.2f} t^2, robust plug-in (2t - R)^2/(24 rho); lower bound for the largest-source regret of ANY rule that is evaluated at every theta: R^2/(24 rho) = {R**2/(24*ng.RHO)*1e3:.3f}e-3")
    for title, f in [("largest-source regret (max over sources of the expected regret), average over laws (s.e. over laws)", lambda a: a.max(1)),
                     ("mean-source regret (average over sources), average over laws (s.e. over laws)", lambda a: a.mean(1))]:
        A(""); A(title + ":"); A("   rule       " + " ".join(f"{'n='+str(n):>15s}" for n in ns) + f"{'n=inf':>16s}")
        for m in rules:
            A(f"   {m:10s} " + " ".join(f"{f(out['reg'][(m, n)]).mean()*1e3:7.3f} ({se(f(out['reg'][(m, n)]))*1e3:5.3f})" for n in ns) + f" {f(out['lim'][m]).mean()*1e3:7.3f} ({se(f(out['lim'][m]))*1e3:5.3f})")
        A("   relative to SAA on the same laws: difference in % of SAA's average [paired s.e. units], share of laws on which the rule is better:")
        for m in rules:
            if m == "saa": continue
            row = []
            for key in ns + ["inf"]:
                a = f(out["lim"][m] if key == "inf" else out["reg"][(m, key)]); b = f(out["lim"]["saa"] if key == "inf" else out["reg"][("saa", key)]); dd = a - b
                row.append(f"{100*dd.mean()/b.mean():+6.1f}% [{dd.mean()/se(dd) if se(dd) > 0 else 0:+5.1f}] {np.mean(a < b):4.2f}")
            A(f"   {m:10s} " + " | ".join(row))
    A(""); A("limit profile: regret at n = inf as a function of t (average over laws):")
    idx = np.linspace(0, len(out["t_fine"]) - 1, 7).astype(int)
    A("   t          " + " ".join(f"{out['t_fine'][i]:8.4f}" for i in idx))
    for m in rules: A(f"   {m:10s} " + " ".join(f"{out['profile'][m].mean(0)[i]*1e3:8.3f}" for i in idx))
    A(""); A("where do the gains come from?  largest-source regret at n = inf, laws split by the position of the optimal weight x_theta")
    A("   (a rule that shrinks towards x = 1/2 gains on central laws and loses on outer ones; the robust plug-in does not shrink):")
    xo = ng.x_opt(out["laws"]); cen = np.abs(xo - 0.5) <= 0.15
    A(f"   rule         central |x_theta - 1/2| <= 0.15 ({int(cen.sum())} laws)    outer ({int((~cen).sum())} laws)    worst law")
    for m in rules:
        a = out["lim"][m].max(1); A(f"   {m:10s} {a[cen].mean()*1e3:12.3f} {a[~cen].mean()*1e3:36.3f} {a.max()*1e3:18.3f}")
    for n in [ns[1], ns[len(ns) // 2]]:
        A(f"   the same at n = {n}: " + "; ".join(f"{m}: {out['reg'][(m, n)].max(1)[cen].mean()*1e3:.2f} / {out['reg'][(m, n)].max(1)[~cen].mean()*1e3:.2f}" for m in rules))
    A(""); A("certificates u(Z_n): mean over all paths, and exceedance = share of paths with regret at the nominal mean > u:")
    for m in rules:
        if m == "saa": continue
        A(f"   {m:10s} " + " | ".join(f"n={n}: {out['cert'][(m, n)]['mean']:.4f} exc {out['cert'][(m, n)]['exc']:.3f}" for n in ns))
    A(""); A("numerical checks:")
    A("   Phi table vs direct evaluation, largest absolute deviation: " + "; ".join(f"(beta, alpha) = {k}: {v:.1e}" for k, v in out["phi_table_error"].items()))
    A(f"   box check (3 - max|z_i| - largest move of the adversary - R), smallest value: {min(out['box_slack'].values()):.3f} (positive: Theta = [-3,3]^2 cannot bind)")
    open(f"{RES}/report_gauss_shift.txt", "w").write("\n".join(L) + "\n"); print("\n".join(L))

TABLE_ROWS = [("saa", r"\gls{SAA}"), ("rplugin", "robust plug-in"), ("rsoft_r4", r"soft robust, $g=\regret$, $\beta=\alpha=4.35$"),
              ("rsoft_r1", r"soft robust, $g=\regret$, $\beta=\alpha=1$"), ("rhard_r", r"hard robust, $g=\regret$"),
              ("rsoft_c1", r"soft robust, $g=c$, $\beta=\alpha=1$")]
def table(out, n_cols=(10, 100)):
    """gauss_shift_results/table_E7_gauss_shift.tex: largest-source regret (1e-3), average over laws, at two sample sizes and
    in the limit; in the limit also for central / outer laws (|x_theta - 1/2| <= 0.15 or not) and for the worst law."""
    n_cols = [n for n in n_cols if n in out["NG"]] or out["NG"][:2]
    xo = ng.x_opt(out["laws"]); cen = np.abs(xo - 0.5) <= 0.15; f = lambda a: f"{a*1e3:.1f}"
    L = [r"\begin{tabular}{l|" + "r" * len(n_cols) + "r|rrr}", r"\hline",
         " & " + " & ".join(f"$n={n}$" for n in n_cols) + r" & $n=\infty$ & central & outer & worst law\\", r"\hline"]
    for m, lab in TABLE_ROWS:
        a = out["lim"][m].max(1)
        L.append(lab + " & " + " & ".join(f(out["reg"][(m, n)].max(1).mean()) for n in n_cols) + f" & {f(a.mean())} & {f(a[cen].mean())} & {f(a[~cen].mean())} & {f(a.max())}" + r"\\")
    L += [r"\hline", r"\end{tabular}"]
    open(f"{RES}/table_E7_gauss_shift.tex", "w").write("\n".join(L) + "\n"); print("\n".join(L)); print(f"central laws: {int(cen.sum())}, outer laws: {int((~cen).sum())}")

if __name__ == "__main__":
    if "--figures" not in sys.argv: compute()
    out = np.load(f"{RES}/E7.npy", allow_pickle=True).item()
    figure(out); report(out); table(out)
    print(f"written: {RES}/E7.npy, {RES}/report_gauss_shift.txt, {RES}/table_E7_gauss_shift.tex, {IMG}/fig_E7_gauss_shift.pdf")
