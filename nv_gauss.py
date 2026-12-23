"""
nv_gauss.py -- Gaussian two-asset control experiment (Section 5.4; smooth model without local stability).
Self-contained: computes, then draws its figure and writes its report.

    python nv_gauss.py              compute (about 10 min) -> gauss_results/E6.npy, then figure and report
    python nv_gauss.py --figures    only redraw gauss_images/fig_E6_gauss.pdf|png and rewrite gauss_results/report_gauss.txt
    python nv_gauss.py --test       tiny sizes into gauss_results_test/ (code check, 1 min)

MODEL.  Returns xi_k ~ N(theta, Sigma) in R^2, Sigma = [[1, .25], [.25, 1]] known, theta in Theta = [-3, 3]^2 unknown;
data enter through the empirical mean z.  Decision x in [0, 1] = weight of asset 1,
    c(x, theta) = -(x theta_1 + (1 - x) theta_2) + rho v(x),   v(x) = (x, 1-x) Sigma (x, 1-x)',   rho = 1/6,
rate function I_theta(z) = (theta - z)' Sigma^{-1} (theta - z) / 2, Regret(x, theta) = (3 rho/2)(x - x_theta)^2.
Consistency constant Lambda = 5 (certified beta = alpha = 4.35 at r = 0.1).
Laws: theta ~ uniform on [-0.1, 0.1]^2, one law per path (x_theta in [0.1, 0.9]).

WORST CASES (Lemma D.2 (i)).  For an objective affine in theta with gradient a,
    max_theta { a'theta - phi(I_theta(z)) } = a'z + Phi(|Sigma^{1/2} a|),   Phi(b) = max_{s >= 0} { s b - phi(s^2/2) },
with a = -(x, 1-x) for g = c and a = (y - x)(1, -1) for each competitor y for g = Regret.  The maximum is over R^2;
the report checks that the box Theta does not bind ("box_slack").

MAP:  1. model   2. worst cases and decision rules   3. experiment (compute)   4. figure and report (read only)
"""
import os, sys, time
import numpy as np
import nv_core as nc                      # only linv (penalty) and golden_min (scalar optimiser) are used

TEST = "--test" in sys.argv
RES = "gauss_results_test" if TEST else "gauss_results"
IMG = "gauss_images_test" if TEST else "gauss_images"

# ---------------------------------------------------------------------------------------------------------- configuration
RATE = 0.1
BETA_GRID = np.logspace(-1.5, 1.5, 5 if TEST else 13)
NG = [10, 200] if TEST else [10, 20, 50, 100, 200, 500, 1000, 2000]
K = 20 if TEST else 200                   # sample paths (each with its own law)
N_LAWS = 20 if TEST else 200              # laws of the gap panel
SEED = 66
# rule -> (method, beta, alpha, plotted).  Fixed before the run.  Rules:
#   soft_r2    beta = alpha = 2: between the default 1 and the certified 4.35
#   soft_ra    small linear part as in the robust newsvendor: alpha = 0.1, beta = 5 (slope 0.1 + e^{-0.5} = 0.71)
#   soft_r3, soft_r4   beta = alpha = 3.16 and 4.35 (certified); quoted in the text, not plotted
RULES = {
    "saa":     ("saa", None, None, True),
    "hard_c":  ("hard_c", None, None, True),
    "hard_r":  ("hard_r", None, None, True),
    "soft_c1": ("soft_c", 1.0, 1.0, True),
    "soft_c5": ("soft_c", 5.0, 5.0, True),
    "soft_r1": ("soft_r", 1.0, 1.0, True),
    "soft_r2": ("soft_r", 2.0, 2.0, True),
    "soft_ra": ("soft_r", 5.0, 0.1, True),
    "soft_r3": ("soft_r", 3.16, 3.16, False),
    "soft_r4": ("soft_r", 4.35, 4.35, False),
}

# ---------------------------------------------------------------------------------------------------------- 1. model
SIG = np.array([[1.0, 0.25], [0.25, 1.0]]); RHO = 1.0 / 6.0
LAM_MAX = np.linalg.eigvalsh(SIG).max()
vpp = 2 * (SIG[0, 0] + SIG[1, 1] - 2 * SIG[0, 1])          # v''(x) = 3
QDIR = np.sqrt(SIG[0, 0] + SIG[1, 1] - 2 * SIG[0, 1])       # |Sigma^{1/2} (1,-1)| = sqrt(1.5)
LAMBDA = 2 * LAM_MAX / (3 * RHO)                            # consistency constant of the corollary (= 5)

def v(x):  return x ** 2 * SIG[0, 0] + (1 - x) ** 2 * SIG[1, 1] + 2 * x * (1 - x) * SIG[0, 1]
def cost(x, th): return -(x * th[..., 0] + (1 - x) * th[..., 1]) + RHO * v(x)
def x_opt(th):   return np.clip(((th[..., 0] - th[..., 1]) / RHO + 2 * (SIG[1, 1] - SIG[0, 1])) / vpp, 0, 1)
def regret(x, th): return cost(x, th) - cost(x_opt(th), th)

# ---------------------------------------------------------------------------------------------------------- 2. rules
S_MAX = 6.0                                                 # search interval for the adversary's displacement s

def Phi(b, r, beta, alpha, hard=False, iters=40):
    """max_{s>=0} { s b - phi(s^2/2) },  phi(t) = linv(t - r) (soft) or the constraint s^2/2 <= r (hard).  b: array."""
    b = np.asarray(b, dtype=float)
    if hard:
        return b * np.sqrt(2 * r)
    f = lambda s: -(s * b - nc.linv(s ** 2 / 2 - r, beta, alpha))
    _, val = nc.golden_min(f, np.zeros_like(b), np.full_like(b, S_MAX), iters=iters)
    return -val

def s_star(b, r, beta, alpha, hard=False):
    """the maximiser s in Phi (size of the adversary's move in the metric of Sigma^{-1}); used only for the box check"""
    if hard: return float(np.sqrt(2 * r))
    f = lambda s: -(s * b - nc.linv(s ** 2 / 2 - r, beta, alpha))
    return float(nc.golden_min(f, np.zeros(1), np.full(1, S_MAX), iters=60)[0][0])

def G_cost(x, z, r, beta, alpha, hard=False):
    """worst case of c(x, .): a = -(x, 1-x), |Sigma^{1/2} a| = sqrt(v(x))."""
    return cost(x, z) + Phi(np.sqrt(v(x)) * np.ones_like(z[..., 0]), r, beta, alpha, hard)

def G_regret(x, z, r, beta, alpha, hard=False, ny=201):
    """max_y { c(x,z) - c(y,z) + Phi(|x-y| sqrt(1.5)) }: grid in y plus local golden refinement."""
    yg = np.linspace(0, 1, ny)
    xx = x[:, None]; zz = z[:, None, :]
    vals = (cost(xx, zz) - cost(yg[None, :], zz)) + Phi(np.abs(xx - yg[None, :]) * QDIR, r, beta, alpha, hard)
    j = np.argmax(vals, axis=1); lo = np.clip(yg[j] - 1 / (ny - 1), 0, 1); hi = np.clip(yg[j] + 1 / (ny - 1), 0, 1)
    f = lambda y: -((cost(x, z) - cost(y, z)) + Phi(np.abs(x - y) * QDIR, r, beta, alpha, hard))
    _, vref = nc.golden_min(f, lo, hi, iters=12)
    return np.maximum(vals.max(1), -vref)

def decide(z, method, r=RATE, beta=1.0, alpha=1.0):
    """z: (K, 2) empirical means.  Returns decisions x (K,) and certificates u (K,) = optimal value."""
    Kz = len(z)
    if method == "saa":        G = lambda x: cost(x, z)
    elif method == "soft_c":   G = lambda x: G_cost(x, z, r, beta, alpha)
    elif method == "hard_c":   G = lambda x: G_cost(x, z, r, beta, alpha, hard=True)
    elif method == "soft_r":   G = lambda x: G_regret(x, z, r, beta, alpha)
    elif method == "hard_r":   G = lambda x: G_regret(x, z, r, beta, alpha, hard=True)
    else: raise ValueError(method)
    x, u = nc.golden_min(G, np.zeros(Kz), np.ones(Kz), iters=30)
    return x, u

def rule(z, name):
    meth, beta, alpha, _ = RULES[name]
    if beta is None: return decide(z, meth)
    return decide(z, meth, beta=beta, alpha=alpha)

# ---------------------------------------------------------------------------------------------------------- 3. experiment
def compute():
    """Result gauss_results/E6.npy:
         gap[(g, "all")]  (betas x laws) regret of the soft rule at z = theta, alpha = beta on the grid, g in soft_r / soft_c
         gap[(g, "mean")], gap[(g, "q90")];   gap_rule[name] = (laws,) gap of every named rule
         reg[(name, n)] = (mean, standard error);   path[(name, n)] = {x, u, reg} per path
         box_slack[(name, n)]: 3 - max|z_i| - (largest possible move of the adversary); positive = the box never binds"""
    os.makedirs(RES, exist_ok=True)
    rng = np.random.default_rng(SEED)                                   # the only use of randomness: laws and data, drawn once
    TP = rng.uniform(-0.1, 0.1, size=(N_LAWS, 2))                       # laws of the gap panel
    TH = rng.uniform(-0.1, 0.1, size=(K, 2))                            # laws of the paths
    X = rng.multivariate_normal(np.zeros(2), SIG, size=(K, max(NG))) + TH[:, None, :]      # (K, N, 2) returns
    Z = {n: X[:, :n, :].mean(1) for n in NG}                            # empirical means
    out = dict(betas=BETA_GRID, NG=NG, Lambda=LAMBDA, rate=RATE, rules=RULES, gap={}, gap_rule={}, reg={}, path={}, box_slack={}, laws=TH, laws_gap=TP)
    b = np.linspace(1e-3, 50, 200000); out["beta_cert"] = float(b[np.argmax(b + np.exp(-b * RATE) >= LAMBDA)])
    print(f"Lambda = {LAMBDA:.2f}, certified beta = {out['beta_cert']:.2f} at r = {RATE}", flush=True)
    for g in ["soft_r", "soft_c"]:                                      # consistency gap: data = law
        Gm = np.array([regret(decide(TP, g, beta=bb, alpha=bb)[0], TP) for bb in BETA_GRID])
        out["gap"][(g, "all")] = Gm; out["gap"][(g, "mean")] = Gm.mean(1).tolist(); out["gap"][(g, "q90")] = np.quantile(Gm, 0.9, axis=1).tolist()
        print(f"gap {g}: mean (e-3) at the beta grid {np.round(Gm.mean(1)*1e3, 4)}", flush=True)
    for name in RULES:
        t0 = time.time()
        out["gap_rule"][name] = regret(rule(TP, name)[0], TP)
        meth, beta, alpha, _ = RULES[name]
        for n in NG:
            x, u = rule(Z[n], name); reg = regret(x, TH)
            out["reg"][(name, n)] = (float(reg.mean()), float(reg.std(ddof=1) / np.sqrt(K))); out["path"][(name, n)] = dict(x=x, u=u, reg=reg)
            if meth != "saa":                                           # box check: the adversary moves z by at most s*sqrt(lambda_max)
                bmax = QDIR if meth.endswith("_r") else 1.0             # largest |Sigma^{1/2} a| over x, y in [0, 1]
                s = s_star(bmax, RATE, beta or 1.0, alpha or 1.0, hard=meth.startswith("hard"))
                out["box_slack"][(name, n)] = float(3.0 - np.abs(Z[n]).max() - s * np.sqrt(LAM_MAX))
        print(f"{name:8s} regret (e-3): " + " ".join(f"n={n}:{out['reg'][(name, n)][0]*1e3:7.3f}" for n in NG) + f"  ({time.time()-t0:.0f}s)", flush=True)
    np.save(f"{RES}/E6.npy", out, allow_pickle=True)

# ---------------------------------------------------------------------------------------------------------- 4. figure, report
STYLE = {"saa": ("SAA", "tab:red", "-", "o"), "hard_c": ("hard, $g=c$", "black", "--", "s"), "hard_r": (r"hard, $g=\mathsf{Regret}$", "black", "-", "s"),
         "soft_c1": (r"soft, $g=c$, $\beta=\alpha=1$", "tab:purple", "--", "D"), "soft_c5": (r"soft, $g=c$, $\beta=\alpha=5$", "tab:orange", "--", "d"),
         "soft_r1": (r"soft, $g=\mathsf{Regret}$, $\beta=\alpha=1$", "tab:green", "-", "D"),
         "soft_r2": (r"soft, $g=\mathsf{Regret}$, $\beta=\alpha=2$", "tab:olive", "-", "d"),
         "soft_ra": (r"soft, $g=\mathsf{Regret}$, $\beta=5$, $\alpha=0.1$", "tab:pink", "-", "X")}

def figure(out):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.grid": True, "grid.alpha": 0.3, "legend.fontsize": 7, "figure.dpi": 150, "lines.linewidth": 1.2, "lines.markersize": 3})
    os.makedirs(IMG, exist_ok=True); betas = out["betas"]; ns = out["NG"]
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.4))
    for g, col, lab in [("soft_r", "tab:green", r"$g=\mathsf{Regret}$"), ("soft_c", "tab:purple", r"$g=c$")]:
        axes[0].plot(betas, out["gap"][(g, "mean")], color=col, marker=".", label=lab + ", mean")
        axes[0].plot(betas, out["gap"][(g, "q90")], color=col, ls="--", lw=0.8, label=lab + ", 90% quantile")
    axes[0].axvline(out["beta_cert"], color="k", lw=0.8, ls=":", label="certified (Cor.)")
    axes[0].set_xscale("log"); axes[0].set_yscale("symlog", linthresh=1e-5); axes[0].set_ylim(bottom=0)
    axes[0].set_xlabel(r"$\beta$ ($\alpha=\beta$)"); axes[0].set_ylabel("consistency gap"); axes[0].set_title("gap over laws, $r=0.1$", fontsize=8); axes[0].legend(fontsize=6)
    for m in [k for k in out["rules"] if out["rules"][k][3]]:
        lab, col, ls, mk = STYLE[m]
        axes[1].errorbar(ns, [out["reg"][(m, n)][0] for n in ns], yerr=[out["reg"][(m, n)][1] for n in ns], color=col, ls=ls, marker=mk, label=lab, capsize=1.5, elinewidth=0.6)
    axes[1].set_xscale("log"); axes[1].set_yscale("log"); axes[1].set_xlabel("sample size $n$"); axes[1].set_title(r"average regret at $\theta$", fontsize=8)
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=6.5, frameon=False)
    fig.tight_layout(rect=[0, 0.16, 1, 1]); fig.savefig(f"{IMG}/fig_E6_gauss.pdf"); fig.savefig(f"{IMG}/fig_E6_gauss.png", dpi=200); plt.close(fig)

def report(out):
    """plain-text list of every number that can be quoted from this experiment"""
    L = []; A = L.append; ns = out["NG"]; betas = out["betas"]; rules = out["rules"]; r = out["rate"]
    A("GAUSSIAN TWO-ASSET CONTROL EXPERIMENT -- numbers for the text (regrets and gaps in units of 1e-3)")
    A(f"Lambda = {out['Lambda']:.3f}; certified beta (alpha = beta, r = {r}) = {out['beta_cert']:.2f}; {len(out['laws'])} paths, {len(out['laws_gap'])} gap laws")
    A(""); A("1. Consistency gap over laws (data = law), alpha = beta on the grid:")
    A("   beta      " + " ".join(f"{b:8.3f}" for b in betas))
    for g in ["soft_r", "soft_c"]:
        G = np.asarray(out["gap"][(g, "all")])
        A(f"   {g} mean " + " ".join(f"{x*1e3:8.4f}" for x in G.mean(1)))
        A(f"   {g} q90  " + " ".join(f"{x*1e3:8.4f}" for x in np.quantile(G, 0.9, axis=1)))
        A(f"   {g} max  " + " ".join(f"{x*1e3:8.4f}" for x in G.max(1)))
        A(f"   {g} share of laws with gap < 1e-9: " + " ".join(f"{x:5.2f}" for x in (G < 1e-9).mean(1)))
    A("   gap of the named rules: " + "; ".join(f"{m}: mean {np.mean(out['gap_rule'][m])*1e3:.4f}, q90 {np.quantile(out['gap_rule'][m], 0.9)*1e3:.4f}, max {np.max(out['gap_rule'][m])*1e3:.4f}" for m in rules if m != "saa"))
    A(""); A("2. Average regret (standard error) per n:")
    A("   rule      " + " ".join(f"{'n='+str(n):>16s}" for n in ns))
    for m in rules: A(f"   {m:9s} " + " ".join(f"{out['reg'][(m, n)][0]*1e3:8.3f} ({out['reg'][(m, n)][1]*1e3:5.3f})" for n in ns))
    A(""); A("3. Relative to SAA on the same paths: difference in % of SAA's average regret, and in paired standard errors [in brackets]:")
    for m in rules:
        if m == "saa": continue
        row = []
        for n in ns:
            dd = out["path"][(m, n)]["reg"] - out["path"][("saa", n)]["reg"]; se = dd.std(ddof=1) / np.sqrt(len(dd))
            row.append(f"{100*dd.mean()/out['reg'][('saa', n)][0]:+6.1f}% [{dd.mean()/se if se > 0 else 0:+5.1f}]")
        A(f"   {m:9s} " + " ".join(f"{x:>16s}" for x in row))
    A("   share of paths with the same decision as SAA (|x - x_SAA| < 1e-5):")
    for m in rules:
        if m == "saa": continue
        A(f"   {m:9s} " + " ".join(f"{np.mean(np.abs(out['path'][(m, n)]['x'] - out['path'][('saa', n)]['x']) < 1e-5):16.2f}" for n in ns))
    A(""); A("4. Certificates u(Z_n) (optimal value of the rule): mean [min, max] over paths, and exceedance = share of paths with regret > u.")
    A("   Floor of a soft certificate at a consistent observation: -linv(-r) = (1 - e^{-beta r})/beta + alpha r.")
    for m in rules:
        if m == "saa": continue
        meth, beta, alpha, _ = rules[m]
        fl = "" if beta is None else f" floor {-nc.linv(-r, beta, alpha):.4f};"
        A(f"   {m:9s}{fl} " + " | ".join(f"n={n}: {out['path'][(m, n)]['u'].mean():.4f} [{out['path'][(m, n)]['u'].min():.4f}, {out['path'][(m, n)]['u'].max():.4f}] exc {np.mean(out['path'][(m, n)]['reg'] > out['path'][(m, n)]['u']):.3f}" for n in ns))
    A(""); A("5. Box check: 3 - max|z_i| - (largest possible move of the adversary); positive means Theta = [-3,3]^2 cannot bind.")
    A("   smallest value over all rules and n: " + f"{min(out['box_slack'].values()):.3f} (attained by {min(out['box_slack'], key=out['box_slack'].get)})")
    open(f"{RES}/report_gauss.txt", "w").write("\n".join(L) + "\n"); print("\n".join(L))

if __name__ == "__main__":
    if "--figures" not in sys.argv: compute()
    out = np.load(f"{RES}/E6.npy", allow_pickle=True).item()
    figure(out); report(out)
    print(f"written: {RES}/E6.npy, {RES}/report_gauss.txt, {IMG}/fig_E6_gauss.pdf")
