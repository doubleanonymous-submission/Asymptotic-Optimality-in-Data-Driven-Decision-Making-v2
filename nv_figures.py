"""
nv_figures.py -- draft figures and tables from results/*.npy, and results/report_numbers.txt (every number quoted 
in the text). The figures and tables of the paper are written by paper_figures.py and paper_tables.py.
It computes nothing new: no solver is called, no random number is drawn.  Safe to rerun at any time.

    python nv_figures.py            all figures, tables and the report, for every result file that exists
    python nv_figures.py --test     the same for results_test/ (output of nv_experiments.py --test)

OUTPUT
    Images/fig_E1_scaling.pdf        scaling in d                               (fig_plot_newsvendor_average_regrets)
    Images/fig_gap_beta.pdf          consistency gap, d = 8 and d = 50          (fig_plot_newsvendor_GapBeta)
    Images/fig_E4_sensitivity.pdf    sensitivity in (beta, r)                   (fig_plot_sensitivity)
    Images/fig_E2_d50.pdf            robust newsvendor at d = 50                (fig_plot_robust_newsvendor)
    Images/fig_E2_d8.pdf             the same at d = 8                          
    Images/fig_E3_modelclass.pdf     parametric model class
    results/table_finite_n.tex       finite-sample rule, fixed confidence       (tab_finite_n)
    results/table_finite_n_r.tex     the same with fixed rate r_n = 0.1         
    results/table_E2.tex             robust newsvendor, n = 2000 and limits     (tab_E2_limits)
    results/table_runtime.tex
    results/report_numbers.txt       every number that is quoted in the text, with standard errors, by experiment
(.png copies of the figures are written next to the .pdf files.)

MAP:  1. styles and names   2. summaries (statistics derived from the stored per-path results)
      3. figures   4. tables   5. report   6. driver
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TEST = "--test" in sys.argv
RES = "results_test" if TEST else "results"
IMG = "Images_test" if TEST else "Images"
plt.rcParams.update({"font.size": 8, "axes.grid": True, "grid.alpha": 0.3, "legend.fontsize": 7,
                     "figure.dpi": 150, "lines.linewidth": 1.2, "lines.markersize": 3})
RATE, DELTA, R_CONT, P_SELL, RHO_T, KAPPA = 0.1, 0.05, 0.2, 1.65, 0.02, 1.0     # constants of nv_experiments.py / nv_core.py (for labels and the report)
LAMBDA = P_SELL ** 2 / (8 * RHO_T)

# ======================================================================================================================
# 1. STYLES AND NAMES
# ======================================================================================================================
STYLE = {  # rule -> (label, color, linestyle, marker)
    "saa":      ("SAA (plug-in)",                           "tab:red",    "-",  "o"),
    "hard_c":   ("hard rate-ball, $g=c$",                   "tab:gray",   "--", "s"),
    "hard_r":   (r"hard rate-ball, $g=\mathsf{Regret}$",    "tab:gray",   "-",  "s"),
    "kl_chi2":  (r"KL-DRO, $\chi^2$-calibrated",            "tab:brown",  "--", "v"),
    "kl_cv":    ("KL-DRO, tuned radius",                    "tab:orange", "-",  "v"),
    "wass_cv":  ("Wasserstein-DRO, tuned radius",           "tab:blue",   "-",  "^"),
    "soft_c1":  (r"soft, $g=c$, $\beta=1$",                 "tab:green",  "--", "D"),
    "soft_r1":  (r"soft, $g=\mathsf{Regret}$, $\beta=1$",   "tab:green",  "-",  "D"),
    "soft_r5":  (r"soft, $g=\mathsf{Regret}$, $\beta=5$",   "tab:olive",  "-",  "d"),
    "rplugin":  ("robust plug-in",                          "tab:cyan",   "-",  "o"),
    "rhard_c":  ("hard RENT-ball, $g=c$",                   "black",      "--", "s"),
    "rhard_r":  (r"hard RENT-ball, $g=\mathsf{Regret}$",    "black",      "-",  "s"),
    "rsoft_c":  (r"soft RENT, $g=c$",                       "tab:purple", "--", "P"),
    "rsoft_r1": (r"soft RENT, $g=\mathsf{Regret}$, $\beta=\alpha=1$",        "tab:purple", "-", "P"),
    "rsoft_r5": (r"soft RENT, $g=\mathsf{Regret}$, $\beta=5$, $\alpha=0.1$", "tab:pink",   "-", "X"),
}
TEXNAME = {"saa": "SAA", "kl_cv": "KL-DRO, tuned", "wass_cv": "Wasserstein-DRO, tuned", "rplugin": "robust plug-in",
           "hard_c": "hard rate-ball, $g=c$", "hard_r": "hard rate-ball, $g=\\mathsf{Regret}$",
           "rhard_c": "hard RENT-ball, $g=c$", "rhard_r": "hard RENT-ball, $g=\\mathsf{Regret}$",
           "soft_r1": "soft, $g=\\mathsf{Regret}$, $\\beta=1$", "rsoft_c": "soft RENT, $g=c$",
           "rsoft_r1": "soft RENT, $g=\\mathsf{Regret}$, $\\beta=\\alpha=1$",
           "rsoft_r5": "soft RENT, $g=\\mathsf{Regret}$, $\\beta=5$, $\\alpha=0.1$",
           "kl": "KL-DRO", "wass": "Wasserstein-DRO", "soft_c": "soft, $g=c$", "soft_r": "soft, $g=\\mathsf{Regret}$"}
E1_PLOTTED = ["saa", "hard_c", "hard_r", "kl_chi2", "kl_cv", "wass_cv", "soft_c1", "soft_r1", "soft_r5"]
E1_ALL = E1_PLOTTED + ["soft_c17", "soft_r17"]
E2_RULES = ["saa", "kl_cv", "wass_cv", "rplugin", "hard_c", "hard_r", "rhard_c", "rhard_r", "soft_r1", "rsoft_c", "rsoft_r1", "rsoft_r5"]
E2L_RULES = ["saa", "hard_c", "soft_c1", "rhard_c", "rsoft_c", "soft_r1", "hard_r", "rplugin", "rsoft_r1", "rsoft_r5", "rhard_r"]

def _load(name):
    p = f"{RES}/{name}.npy"
    return np.load(p, allow_pickle=True).item() if os.path.exists(p) else None

def _save(fig, name):
    os.makedirs(IMG, exist_ok=True)
    fig.savefig(f"{IMG}/{name}.pdf"); fig.savefig(f"{IMG}/{name}.png", dpi=200); plt.close(fig)

def _dims(prefix):
    """support sizes d for which results/<prefix>_d<d>.npy exists, sorted"""
    return sorted(int(f[len(prefix) + 2:-4]) for f in os.listdir(RES) if f.startswith(prefix + "_d") and f.endswith(".npy"))

# ======================================================================================================================
# 2. SUMMARIES
# ======================================================================================================================
def linv(y, beta, alpha): return (np.exp(beta * y) - 1.0) / beta + alpha * y          # inverse penalty ell^{-1}_{alpha,beta}
def floor(rate, beta, alpha): return float(-linv(-rate, beta, alpha))                 # certificate floor -ell^{-1}(-rate)
def sem(v): v = np.asarray(v); return float(v.std(ddof=1) / np.sqrt(v.size)) if v.size > 1 else float("nan")

def beta_certified(r, Lam=LAMBDA):
    """smallest beta with beta + exp(-beta r) >= Lambda (corollary, alpha = beta)"""
    b = np.linspace(1e-3, 2 * Lam, 200000); return float(b[np.argmax(b + np.exp(-b * r) >= Lam)])

def max_regret(d):
    """max over x in [0,1] and theta in Delta_d of Regret(x, theta); attained at x in {0, 1} and a vertex theta = e_i
    (the regret is convex in x and in theta)."""
    s = np.arange(1, d + 1) / d; yg = np.linspace(0, 1, 20 * d + 1)
    h = lambda x: KAPPA * x + RHO_T * x ** 2 - P_SELL * np.minimum(x, s)
    best = np.min(np.array([h(y) for y in yg]), axis=0)                                # min_y h(y, s_i); the minimiser is y = s_i (on the grid)
    return float(max((h(0.0) - best).max(), (h(1.0) - best).max()))

def paired(a, b):
    """mean of a - b, its standard error, and the ratio (a, b: per-path or per-law values on the SAME paths/laws)"""
    dd = np.asarray(a) - np.asarray(b); se = sem(dd)
    return float(dd.mean()), se, (float(dd.mean() / se) if se > 0 else 0.0)

def e2_summary(entry, saa=None):
    """finite-n robust experiment: entry["reg"] has shape (laws, sources, paths), regret at the nominal law.
    largest source mean (LSM) per law = max over sources of the mean over paths."""
    reg = np.asarray(entry["reg"]); lsm = reg.mean(2).max(1)
    s = dict(lsm=lsm, largest_mean=float(lsm.mean()), largest_sem=sem(lsm), largest_max=float(lsm.max()),
             mean_all=float(reg.mean()), mean_all_sem=sem(reg))
    if saa is not None: s["win"] = float(np.mean(lsm < np.asarray(saa["reg"]).mean(2).max(1) - 1e-9))     # share of laws on which the rule beats SAA
    return s

def e2l_summary(entry, saa=None):
    """limits: entry["regret"] has shape (laws, sources); largest source regret per law"""
    reg = np.asarray(entry["regret"]); lg = reg.max(1)
    s = dict(lsm=lg, largest_mean=float(lg.mean()), largest_sem=sem(lg), largest_med=float(np.median(lg)), largest_max=float(lg.max()), mean_all=float(reg.mean()))
    if saa is not None: s["win"] = float(np.mean(lg < np.asarray(saa["regret"]).max(1) - 1e-9))
    return s

# ======================================================================================================================
# 3. FIGURES
# ======================================================================================================================
def plot_E1(E1):
    D = sorted(k for k in E1 if isinstance(k, (int, np.integer)))
    fig, axes = plt.subplots(1, len(D), figsize=(2.6 * len(D), 3.1)); axes = np.atleast_1d(axes)
    for ax, d in zip(axes, D):
        for m in E1_PLOTTED:
            if not E1[d].get(m): continue
            ns = sorted(E1[d][m]); lab, col, ls, mk = STYLE[m]
            ax.errorbar(ns, [E1[d][m][n]["mean"] for n in ns], yerr=[E1[d][m][n]["sem"] for n in ns], color=col, ls=ls, marker=mk, label=lab, capsize=1.5, elinewidth=0.6)
        ax.set_xscale("log"); ax.set_yscale("symlog", linthresh=1e-4); ax.set_ylim(bottom=0)
        ax.set_xlabel("sample size $n$"); ax.set_title(f"$d={d}$")
    axes[0].set_ylabel(r"average regret at $\theta$")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=7, frameon=False)
    fig.tight_layout(rect=[0, 0.17, 1, 1]); _save(fig, "fig_E1_scaling")

def plot_E2(E2, d):
    """four panels: LSM (mean over laws), LSM (worst law), mean over all, R-misspecification of the soft RENT regret rule"""
    fig, axes = plt.subplots(1, 4, figsize=(10.4, 3.4)); ns = sorted(E2["saa"])
    panels = [("largest_mean", "largest source mean, mean over laws"), ("largest_max", "largest source mean, worst law"), ("mean_all", "mean over laws, sources and paths")]
    S = {m: {n: e2_summary(E2[m][n]) for n in ns} for m in E2_RULES}
    for ax, (key, ttl) in zip(axes[:3], panels):
        for m in E2_RULES:
            lab, col, ls, mk = STYLE[m]
            err = [S[m][n]["mean_all_sem"] if key == "mean_all" else 0.0 for n in ns]          # error bars in the third panel only
            ax.errorbar(ns, [S[m][n][key] for n in ns], yerr=err, color=col, ls=ls, marker=mk, label=lab, capsize=1.5, elinewidth=0.6)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("sample size $n$"); ax.set_title(ttl, fontsize=8)
    axes[0].set_ylabel(r"regret at the nominal law $\theta$")
    ns_R = sorted({n for n, _ in E2["Rmodel"]})
    for Rm, mk in zip([R_CONT / 2, R_CONT, 2 * R_CONT], ["v", "P", "^"]):
        axes[3].plot(ns_R, [e2_summary(E2["Rmodel"][(n, Rm)])["largest_mean"] for n in ns_R], marker=mk, label=f"$R_{{\\rm model}}={Rm:.2f}$")
    axes[3].set_xscale("log"); axes[3].set_yscale("log"); axes[3].set_xlabel("sample size $n$"); axes[3].margins(y=0.3)
    axes[3].set_title(f"soft RENT, assumed $R$ (true $R={R_CONT}$)", fontsize=8); axes[3].legend(fontsize=6)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=7, frameon=False)
    fig.tight_layout(rect=[0, 0.2, 1, 1]); _save(fig, f"fig_E2_d{d}")

def plot_E3(out):
    r_list = out["r_list"]
    fig, axes = plt.subplots(1, 3, figsize=(7.8, 4.0))
    for case, ls in [("well specified", "-"), ("misspecified", "--")]:
        res = out["cases"][case]; ns = sorted(res)
        for r, col in zip(r_list, ["tab:blue", "tab:orange"]):
            axes[0].plot(ns, [res[n][("illposed", r)] for n in ns], ls=ls, color=col, marker="o", label=f"{case}, $r={r:.3f}$")
            axes[1].plot(ns, [res[n][("cert_soft", r)] for n in ns], ls=ls, color=col, marker="D", label=f"soft, {case}, $r={r:.3f}$")
            axes[1].plot(ns, [res[n][("cert_hard", r)] for n in ns], ls=ls, color=col, marker="s", alpha=0.5, label=f"hard, {case}, $r={r:.3f}$")
        r0 = r_list[0]
        axes[2].plot(ns, [res[n][("reg_soft_r", r0)]["mean"] for n in ns], ls=ls, color="tab:green", marker="D", label=f"soft, $g=$Regret ({case})")
        axes[2].plot(ns, [res[n][("reg_hard_r_fb", r0)]["mean"] for n in ns], ls=ls, color="tab:gray", marker="s", label=f"hard, plug-in when empty ({case})")
        axes[2].plot(ns, [res[n]["reg_plugin"]["mean"] for n in ns], ls=ls, color="tab:red", marker="o", label=f"parametric plug-in ({case})")
        axes[2].plot(ns, [res[n]["reg_saa"]["mean"] for n in ns], ls=ls, color="tab:purple", marker="^", label=f"SAA, nonparametric ({case})")
        axes[1].axhline(res[ns[0]]["true_cost"], color="k", lw=0.6, ls=ls)
    axes[0].set_xscale("log"); axes[0].set_ylabel("prob. that the hard set is empty"); axes[0].set_title("hard set empty", fontsize=8)
    axes[1].set_xscale("log"); axes[1].set_title("median certificate $u(Z_n)$ ($g=c$)", fontsize=8)
    axes[2].set_xscale("log"); axes[2].set_yscale("log"); axes[2].set_title(f"regret, $r={r_list[0]:.3f}$, $g=$Regret", fontsize=8)
    for ax in axes: ax.set_xlabel("sample size $n$")
    fig.tight_layout(rect=[0, 0.32, 1, 1])
    for ax, xc in zip(axes, [0.18, 0.5, 0.83]):
        h, l = ax.get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", bbox_to_anchor=(xc, 0.0), ncol=1, fontsize=6, frameon=False)
    _save(fig, "fig_E3_modelclass")

def plot_gap(E4):
    """E4: {d: result}.  Rows = objective (shared y-axis per objective), columns = d; mean (solid), 90% quantile (dashed).
    The certified threshold exists for the regret objective only and is drawn there (at r = 0.1)."""
    D = sorted(E4); fig, axes = plt.subplots(2, len(D), figsize=(3.0 * len(D), 3.5), sharex=True, sharey="row", squeeze=False)
    for row, (g, ttl, lin) in enumerate([("soft_r", r"$g=\mathsf{Regret}$", 1e-6), ("soft_c", r"$g=c$", 1e-5)]):
        for col, d in enumerate(D):
            ax = axes[row, col]; betas = E4[d]["betas"]; gaps = E4[d]["gaps"]
            for r, c in zip(sorted({k[1] for k in gaps}), ["tab:blue", "tab:green", "tab:orange"]):
                ax.plot(betas, gaps[(g, r, "mean")], color=c, marker=".", label=f"$r={r:g}$")
                ax.plot(betas, gaps[(g, r, "q90")], color=c, ls="--", lw=0.8)
            if g == "soft_r": ax.axvline(beta_certified(RATE), color="k", lw=0.8, ls=":", label="certified threshold" if col == 0 else None)
            ax.set_xscale("log"); ax.set_yscale("symlog", linthresh=lin); ax.set_ylim(bottom=0)
            ax.set_title(ttl + f", $d={d}$", fontsize=8, pad=3)
            if row == 1: ax.set_xlabel(r"$\beta$")
            if col == 0: ax.set_ylabel("consistency gap")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=7, frameon=False)
    fig.tight_layout(rect=[0, 0.05, 1, 1], h_pad=0.6); _save(fig, "fig_gap_beta")

def plot_sens(E4):
    """regret as a function of beta at the two sample sizes, one row per d; legend below"""
    D = sorted(E4); fig, axes = plt.subplots(len(D), 2, figsize=(6.4, 2.5 * len(D)), sharex=True, squeeze=False)
    for row, d in enumerate(D):
        betas = E4[d]["betas"]; ns = sorted({k[0] for k in E4[d] if isinstance(k, tuple) and len(k) == 2 and k[1] == "saa"})
        rs = sorted({k[2] for k in E4[d] if isinstance(k, tuple) and len(k) == 3 and k[1] in ("soft_c", "soft_r")})
        for col, n in enumerate(ns[:2]):
            ax = axes[row, col]
            for g, ls in [("soft_c", "--"), ("soft_r", "-")]:
                for r, c in zip(rs, ["tab:blue", "tab:green", "tab:orange"]):
                    gl = "c" if g == "soft_c" else "\\mathsf{Regret}"
                    ax.plot(betas, E4[d][(n, g, r)], ls=ls, color=c, marker=".", label=f"$g={gl}$, $r={r}$")
            ax.axhline(E4[d][(n, "saa")], color="tab:red", lw=1, label="SAA")
            ax.axvline(beta_certified(RATE), color="k", lw=0.8, ls=":", label=r"certified $\beta$ (Cor., $r=0.1$)")
            ax.set_xscale("log"); ax.set_yscale("log"); ax.set_title(f"$d={d}$, $n={n}$", fontsize=8)
            if row == len(D) - 1: ax.set_xlabel(r"penalty parameter $\beta$ ($\alpha=\beta$)")
            if col == 0: ax.set_ylabel(r"average regret at $\theta$")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=6, frameon=False)
    fig.tight_layout(rect=[0, 0.09, 1, 1]); _save(fig, "fig_E4_sensitivity")

# ======================================================================================================================
# 4. TABLES
# ======================================================================================================================
def fn_row(FN, d, design, n, beta=1.0):
    """entries of one (d, design, n) of the finite-sample experiment; None where the rule is not defined"""
    g = lambda rule, b: FN["res"].get((d, design, n, rule, b))
    return dict(saa=g("saa", None), hard=g("hard_C", None), star=g("star", beta), types=g("plus_types", beta), C=g("plus_C", beta))

def fn_grid(FN, design, beta=1.0):
    keys = sorted({(k[0], k[2]) for k in FN["res"] if k[1] == design and k[3] == "star" and k[4] == beta})
    return [(d, n) for d, n in keys if all(fn_row(FN, d, design, n, beta)[q] is not None for q in ("saa", "hard", "star"))]

def b_term(FN, d, design, n, which):
    """error term b^+_n; stored with the rule, recomputed here (same formula as nv_core.b_plus) where the rule is undefined"""
    import nv_core as nc
    rn = RATE if design == "r" else np.log(1.0 / DELTA) / n
    return float(nc.b_plus(n, d, rn, exact=(which == "C")))

def table_FN(FN, design, fname):
    f3 = lambda e, k="u", sc=1.0, p=3: "--" if e is None else f"{np.mean(e[k])*sc:.{p}f}"
    L = [f"% {fname}: finite-sample rule, design '{design}' (" + ("r_n = log(1/delta)/n, delta = 0.05" if design == "delta" else "r_n = 0.1") + "); written by nv_figures.py from results/FN.npy",
         "\\begin{tabular}{rr|rr|rrr|rrrr}", "\\hline",
         " & & \\multicolumn{2}{c|}{error term} & \\multicolumn{3}{c|}{average certificate} & \\multicolumn{4}{c}{average regret ($\\times10^{-3}$)}\\\\",
         "$d$ & $n$ & $b^{+,\\mathsf{types}}_n$ & $b^{+,C_{d,n}}_n$ & $\\bar\\off^{+,\\mathsf{types}}_n$ & $\\bar\\off^{+,C_{d,n}}_n$ & $\\bar\\off^{\\mathsf{hard}}_n$ & \\gls{SAA} & $\\optimal{\\dec}$ & $\\dec^+_n$ & hard\\\\", "\\hline"]
    last = None
    for d, n in fn_grid(FN, design):
        r = fn_row(FN, d, design, n)
        if last is not None and d != last: L.append("\\hline")
        L.append(f"{d} & {n} & {b_term(FN, d, design, n, 'types'):.3f} & {b_term(FN, d, design, n, 'C'):.3f} & {f3(r['types'])} & {f3(r['C'])} & {f3(r['hard'])} & "
                 f"{f3(r['saa'], 'reg', 1e3, 2)} & {f3(r['star'], 'reg', 1e3, 2)} & {f3(r['C'], 'reg', 1e3, 2)} & {f3(r['hard'], 'reg', 1e3, 2)}\\\\"); last = d
    open(f"{RES}/{fname}", "w").write("\n".join(L + ["\\hline", "\\end{tabular}"]) + "\n")

def table_E2(E2, L_hi, L_lo, d_hi, d_lo, n=None):
    """results/table_E2.tex: d_hi at the largest n | d_hi limits | d_lo limits; columns mean (se), worst law, win"""
    n = n or max(E2["saa"])
    with open(f"{RES}/table_E2.tex", "w") as f:
        f.write("\\begin{tabular}{lrrrrrrrrr}\n\\hline\n")
        f.write(f" & \\multicolumn{{3}}{{c}}{{$d={d_hi}$, $n={n}$}} & \\multicolumn{{3}}{{c}}{{$d={d_hi}$, $n=\\infty$}} & \\multicolumn{{3}}{{c}}{{$d={d_lo}$, $n=\\infty$}}\\\\\n")
        f.write("rule & mean & worst law & win & mean & worst law & win & mean & worst law & win\\\\\n\\hline\n")
        for m in E2_RULES:
            s = e2_summary(E2[m][n], E2["saa"][n])
            row = f"{TEXNAME[m]} & {s['largest_mean']*1e3:.1f} ({s['largest_sem']*1e3:.1f}) & {s['largest_max']*1e3:.1f} & {s['win']:.2f}"
            for L in (L_hi, L_lo):
                if L is not None and m in L:
                    t = e2l_summary(L[m], L["saa"]); row += f" & {t['largest_mean']*1e3:.1f} & {t['largest_max']*1e3:.1f} & {t['win']:.2f}"
                else: row += " & -- & -- & --"                       # tuned baselines: no limit computed (limit = SAA)
            f.write(row + "\\\\\n")
        f.write("\\hline\n\\end{tabular}\n")

def table_RT(RT):
    rows = RT["rows"]; D = [row["d"] for row in rows]
    names = [("saa", "SAA"), ("kl", "KL-DRO"), ("wass", "Wasserstein-DRO"), ("hard_c", "hard rate-ball, $g=c$"), ("soft_c", "soft, $g=c$"),
             ("hard_r", "hard rate-ball, $g=\\mathsf{Regret}$"), ("soft_r", "soft, $g=\\mathsf{Regret}$")]
    with open(f"{RES}/table_runtime.tex", "w") as f:
        f.write("\\begin{tabular}{l" + "r" * len(D) + "}\n\\hline\n")
        f.write("method / $d$ & " + " & ".join(str(d) for d in D) + "\\\\\n\\hline\n")
        for key, lab in names:
            cells = []
            for row in rows:
                a, b = row.get((key, 1), np.nan), row.get((key, 50), np.nan)
                cells.append("--" if np.isnan(a) else (f"{1e3*a:.0f} / {1e3*b:.1f}" if not np.isnan(b) else f"{1e3*a:.0f} / --"))
            f.write(lab + " & " + " & ".join(cells) + "\\\\\n")
        f.write("\\hline\n\\end{tabular}\n")

# ======================================================================================================================
# 5. REPORT: every number that is quoted in the text.  Regrets and gaps in units of 1e-3 unless stated.
# ======================================================================================================================
def rep_constants(A):
    A("0. CONSTANTS")
    A(f"   Lambda = p^2/(8 rho) = {LAMBDA:.4f};  certified beta (alpha = beta): " + ", ".join(f"r={r:g}: {beta_certified(r):.2f}" for r in [0.01, 0.1, 0.5, 1.0, 10.0]))
    A("   certificate floor -linv(-r) at r = 0.1: " + ", ".join(f"beta=alpha={b:g}: {floor(RATE, b, b):.4f}" for b in [1.0, 3.16, 5.0, 17.02]) + f";  alpha=0.1, beta=5: {floor(RATE, 5.0, 0.1):.4f}")
    A("   floor at the certified slope, beta = alpha = 17.02: " + ", ".join(f"r={r:g}: {floor(r, 17.02, 17.02):.3f}" for r in [0.01, 0.03, 0.05, 0.1]))
    A("   largest possible regret max_{x,theta} Regret: " + ", ".join(f"d={d}: {max_regret(d):.4f}" for d in [8, 50, 200]))
    A("   guarantee level e^{-n r} at r = 0.1: " + ", ".join(f"n={n}: {np.exp(-RATE*n):.2e}" for n in [30, 50, 90]))

def rep_E1(A, E1):
    A(""); A("1. E1 -- SCALING IN d (epistemic newsvendor, r = 0.1).  K paths, each with its own law; regret at that law.")
    for d in sorted(k for k in E1 if isinstance(k, (int, np.integer))):
        ns = sorted(E1[d]["saa"]); K = len(E1[d]["saa"][ns[0]]["reg"]); saa = E1[d]["saa"]
        A(f"   d = {d}, K = {K}"); A("   average regret (standard error):")
        A("     rule      " + " ".join(f"{'n='+str(n):>15s}" for n in ns))
        rules = [m for m in E1_ALL if E1[d].get(m)]
        nf = [n for n in ns if all(n in E1[d][m] for m in rules)]            # sample sizes at which every rule is finished (partial runs)
        for m in rules: A(f"     {m:9s} " + " ".join((f"{E1[d][m][n]['mean']*1e3:8.3f} ({E1[d][m][n]['sem']*1e3:4.2f})" if n in E1[d][m] else " " * 15) for n in ns))
        A("   relative to SAA in % of SAA's average regret [difference in paired standard errors, same paths]:")
        for m in rules[1:]:
            A(f"     {m:9s} " + " ".join((lambda p: f"{100*p[0]/saa[n]['mean']:+7.1f}% [{p[2]:+4.1f}]")(paired(E1[d][m][n]["reg"], saa[n]["reg"])) if n in E1[d][m] else " " * 15 for n in ns))
        A("   ratio to SAA:  " + "; ".join(f"{m}: " + " ".join(f"{E1[d][m][n]['mean']/saa[n]['mean']:.2f}" for n in nf) for m in ("hard_r", "hard_c") if E1[d].get(m)))
        A("   share of paths with the SAA decision (|x - x_SAA| < 1e-5):")
        for m in rules[1:]: A(f"     {m:9s} " + " ".join(f"{np.mean(np.abs(E1[d][m][n]['x'] - saa[n]['x']) < 1e-5):15.2f}" if n in E1[d][m] else " " * 15 for n in ns))
        if E1[d].get("soft_r1") and E1[d].get("soft_c1"):
            A("   soft regret rule relative to soft cost rule (beta = 1), %: " + " ".join(f"n={n}: {100*(E1[d]['soft_r1'][n]['mean']/E1[d]['soft_c1'][n]['mean']-1):+.0f}" for n in nf))
        A("   90% quantile of the regret: " + "; ".join(f"{m}: " + " ".join(f"{E1[d][m][n]['q90']*1e3:.2f}" for n in nf) for m in ("saa", "soft_r1") if E1[d].get(m)))
        rad = E1[d].get("radius", {})
        for m, lab in [("kl_cv", "tuned KL multiplier c (radius c/n)"), ("wass_cv", "tuned Wasserstein multiplier c (radius c/sqrt(n))")]:
            A(f"   {lab}: " + " ".join(f"n={n}: {rad[(m, n)]:g}" for n in ns if (m, n) in rad))

def rep_E4(A, E4):
    A(""); A("2. E4 -- CONSISTENCY GAP OVER LAWS (data = law) AND SENSITIVITY IN (beta, r); alpha = beta")
    for d in sorted(E4):
        o = E4[d]; betas = np.asarray(o["betas"]); gaps = o.get("gaps", {})
        if "margins" in o:
            m = np.asarray(o["margins"]); Lr = np.where(m > 0, P_SELL / (8 * np.maximum(m, 1e-300)), np.inf); Lc = np.where(m > 0, P_SELL / (2 * np.maximum(m, 1e-300)), np.inf)
            A(f"   d = {d}: {len(m)} gap laws; margin m_theta: median {np.median(m):.4f}, mean {m.mean():.4f}; p/(8 m) at the median margin {P_SELL/(8*np.median(m)):.1f};"
              f" share of laws with p/(8 m_theta) < Lambda: {np.mean(Lr < LAMBDA):.3f}")
            A("     share of laws for which consistency is certified at slope beta + e^{-beta r}:")
            A("     beta                                          " + " ".join(f"{b:7.3f}" for b in betas))
            for r in sorted({k[1] for k in gaps}):
                A(f"     r={r:<5g} certified, regret (min{{p/(8m), Lambda}}) " + " ".join(f"{np.mean(b + np.exp(-b*r) >= np.minimum(Lr, LAMBDA)):7.3f}" for b in betas))
                A(f"     r={r:<5g} certified, cost (p/(2m))               " + " ".join(f"{np.mean(b + np.exp(-b*r) >= Lc):7.3f}" for b in betas))
        for g in ["soft_r", "soft_c"]:
            for r in sorted({k[1] for k in gaps if k[0] == g}):
                A(f"     {g} r={r:<5g} mean gap        " + " ".join(f"{x*1e3:7.4f}" for x in gaps[(g, r, 'mean')]))
                A(f"     {g} r={r:<5g} 90% quantile    " + " ".join(f"{x*1e3:7.4f}" for x in gaps[(g, r, 'q90')]))
                A(f"     {g} r={r:<5g} share gap<1e-6  " + " ".join(f"{x:7.3f}" for x in gaps[(g, r, 'frac_zero')]))
        ns = sorted({k[0] for k in o if isinstance(k, tuple) and len(k) == 2 and k[1] == "saa"})
        for n in ns:
            A(f"   d = {d}, sensitivity at n = {n}: SAA {o[(n, 'saa')]*1e3:.3f}; regret of the soft rule relative to SAA in % [paired standard errors]:")
            for g in ["soft_r", "soft_c"]:
                for r in sorted({k[2] for k in o if isinstance(k, tuple) and len(k) == 3 and k[1] == g}):
                    row = []
                    for i in range(len(betas)):
                        p = paired(o[(n, g, r, "all")][i], o[(n, "saa", "all")]); row.append(f"{100*p[0]/o[(n, 'saa')]:+6.1f}[{p[2]:+4.1f}]")
                    A(f"     {g} r={r:<5g} " + " ".join(row))

def rep_FN(A, FN):
    A(""); A("3. FN -- FINITE-SAMPLE RULE (g = Regret).  Certificates in natural units, regrets in 1e-3.")
    for design, ttl in [("delta", "fixed confidence, r_n = log(1/0.05)/n   [table_finite_n.tex]"), ("r", "fixed rate, r_n = 0.1   [table_finite_n_r.tex]")]:
        A(f"   design '{design}': {ttl};  beta = alpha = 1")
        for d, n in fn_grid(FN, design):
            r = fn_row(FN, d, design, n); K = len(r["saa"]["reg"]); rn = r["star"]["r_n"]
            A(f"   d={d} n={n} (K={K}) r_n={rn:.5f}  b+ types {b_term(FN, d, design, n, 'types'):.3f}, C {b_term(FN, d, design, n, 'C'):.3f};  hard radius {r['hard']['rate']:.4f}")
            A("      regret (se): " + "  ".join(f"{lab} {np.mean(e['reg'])*1e3:.3f} ({sem(e['reg'])*1e3:.3f})" if e else f"{lab} --" for lab, e in [("SAA", r["saa"]), ("X*", r["star"]), ("X+types", r["types"]), ("X+C", r["C"]), ("hard", r["hard"])])
                 + (f";  hard/X+C {np.mean(r['hard']['reg'])/np.mean(r['C']['reg']):.2f}" if r["C"] else "") + f";  hard/SAA {np.mean(r['hard']['reg'])/np.mean(r['saa']['reg']):.1f}")
            cert = []
            for lab, e, bb in [("X*", r["star"], 0.0), ("X+types", r["types"], None), ("X+C", r["C"], None)]:
                if e is None: cert.append(f"{lab} --"); continue
                fl = floor(e["rate"], 1.0, 1.0)
                cert.append(f"{lab} {e['u'].mean():.4f} [{e['u'].min():.4f},{e['u'].max():.4f}] floor {fl:.4f} (max dist {np.max(np.abs(e['u']-fl)):.1e}) exc {np.mean(e['reg'] > e['u']):.3f}")
            e = r["hard"]; cert.append(f"hard {e['u'].mean():.4f} [{e['u'].min():.4f},{e['u'].max():.4f}] exc {np.mean(e['reg'] > e['u']):.3f}")
            A("      certificate mean [min,max]: " + "  ".join(cert) + (f";  X+C/hard {r['C']['u'].mean()/e['u'].mean():.1f}" if r["C"] else "")
              + (f";  X+types/X+C {r['types']['u'].mean()/r['C']['u'].mean():.2f}" if r["types"] and r["C"] else ""))
            if r["C"]: A(f"      share of paths with X+ (C) = X*: {np.mean(np.abs(r['C']['x']-r['star']['x']) < 1e-5):.2f};  (r_n + b+_C)/r_n = {(rn + r['C']['b'])/rn:.1f};  certificate > largest possible regret: {'yes' if r['C']['u'].mean() > max_regret(d) else 'no'}")
    extra = sorted({k[4] for k in FN["res"] if k[3] == "star" and k[4] not in (None, 1.0)})
    for beta in extra:
        A(f"   other penalty beta = alpha = {beta} (fixed rate r_n = 0.1):")
        for d, n in fn_grid(FN, "r", beta):
            r = fn_row(FN, d, "r", n, beta); s = r["saa"]
            parts = [f"SAA {np.mean(s['reg'])*1e3:.3f}"]
            for lab, e in [("X*", r["star"]), ("X+types", r["types"]), ("X+C", r["C"])]:
                if e is None: parts.append(f"{lab} --"); continue
                fl = floor(e["rate"], beta, beta)
                parts.append(f"{lab} regret {np.mean(e['reg'])*1e3:.3f} cert {e['u'].mean():.4f} (floor {fl:.4f}, max dist {np.max(np.abs(e['u']-fl)):.1e}) exc {np.mean(e['reg'] > e['u']):.3f} =SAA on {np.mean(np.abs(e['x']-s['x']) < 1e-5):.2f}")
            A(f"      d={d} n={n}: " + " | ".join(parts))

def rep_E2(A, d, E2, L):
    A(""); A(f"4. E2 -- ROBUST NEWSVENDOR, d = {d} (R = {R_CONT}, r = {RATE}).  LSM = largest source mean per law.")
    if E2 is not None and all(m in E2 and E2[m] for m in E2_RULES):
        reg0 = np.asarray(next(iter(E2["saa"].values()))["reg"]); A(f"   finite n: {reg0.shape[0]} laws x {reg0.shape[1]} vertex sources x {reg0.shape[2]} paths")
        for n in sorted(E2["saa"]):
            if any(n not in E2[m] for m in E2_RULES): continue
            A(f"   n = {n}:   rule      LSM mean (se)   worst law   win   mean over all (se) | LSM minus SAA, paired (se)")
            S = {m: e2_summary(E2[m][n], E2["saa"][n]) for m in E2_RULES}
            for m in E2_RULES:
                p = paired(S[m]["lsm"], S["saa"]["lsm"])
                A(f"            {m:9s} {S[m]['largest_mean']*1e3:7.2f} ({S[m]['largest_sem']*1e3:5.2f}) {S[m]['largest_max']*1e3:9.2f} {S[m]['win']:6.2f} {S[m]['mean_all']*1e3:9.2f} ({S[m]['mean_all_sem']*1e3:4.2f}) | {p[0]*1e3:+7.2f} ({p[1]*1e3:.2f})")
            for a, b in [("rsoft_r1", "rhard_r"), ("rsoft_r5", "rhard_r"), ("rsoft_r1", "rplugin")]:
                p = paired(S[a]["lsm"], S[b]["lsm"]); A(f"            LSM {a} minus {b}, paired: {p[0]*1e3:+.2f} ({p[1]*1e3:.2f})")
            rad = E2.get("radius", {})
            for m in ("kl_cv", "wass_cv"):
                cs = [v for k, v in sorted(rad.items(), key=lambda kv: kv[0][2]) if k[0] == m and k[1] == n]
                if cs: A(f"            tuned multipliers {m}: {cs}")
        A("   R-misspecification, soft RENT regret rule (beta = alpha = 1): LSM mean (se) / worst law")
        for (n, Rm), e in sorted(E2["Rmodel"].items()):
            s = e2_summary(e); A(f"            n={n} R_model={Rm:g}: {s['largest_mean']*1e3:.2f} ({s['largest_sem']*1e3:.2f}) / {s['largest_max']*1e3:.2f}")
    if L is not None and "saa" in L:
        rules = [m for m in E2L_RULES if m in L]; S = {m: e2l_summary(L[m], L["saa"]) for m in rules}
        saa = S["saa"]["lsm"]; big = saa >= np.quantile(saa, 0.75); small = saa <= np.quantile(saa, 0.25)
        A(f"   limits n = infinity: {len(saa)} laws x {d} vertex sources (largest source regret per law)")
        A("            rule      mean (se)      median   worst law   win   mean over all | minus SAA, paired (se) | hardest quarter of laws: SAA -> rule | easiest quarter")
        for m in rules:
            p = paired(S[m]["lsm"], saa)
            A(f"            {m:9s} {S[m]['largest_mean']*1e3:6.2f} ({S[m]['largest_sem']*1e3:4.2f}) {S[m]['largest_med']*1e3:8.2f} {S[m]['largest_max']*1e3:9.2f} {S[m]['win']:6.2f} {S[m]['mean_all']*1e3:9.2f}       | {p[0]*1e3:+6.2f} ({p[1]*1e3:.2f})"
              f"       | {saa[big].mean()*1e3:6.1f} -> {S[m]['lsm'][big].mean()*1e3:6.1f}   | {saa[small].mean()*1e3:6.1f} -> {S[m]['lsm'][small].mean()*1e3:6.1f}")
        for a, b in [("rsoft_r1", "rhard_r"), ("rsoft_r5", "rhard_r"), ("rsoft_r1", "rplugin")]:
            if a in S and b in S: p = paired(S[a]["lsm"], S[b]["lsm"]); A(f"            {a} minus {b}, paired: {p[0]*1e3:+.2f} ({p[1]*1e3:.2f})")
        if "margins" in L: A(f"            margins of the nominal laws: median {np.median(L['margins']):.4f}")

def rep_rest(A, E3, ACC, VX, RT):
    if E3 is not None and "cases" in E3:
        A(""); A(f"5. E3 -- PARAMETRIC MODEL CLASS.  distance of the misspecified law to the curve R_inf = {E3['R_inf']:.4f}; r in {[round(r, 4) for r in E3['r_list']]}")
        for case, res in E3["cases"].items():
            for n in sorted(res):
                A(f"   {case:15s} n={n:5d}: P(hard set empty) " + " ".join(f"{res[n][('illposed', r)]:.3f}" for r in E3["r_list"]) + " | median certificate soft " + " ".join(f"{res[n][('cert_soft', r)]:.4f}" for r in E3["r_list"])
                  + " hard " + " ".join(f"{res[n][('cert_hard', r)]:.4f}" for r in E3["r_list"]) + f" (optimal cost {res[n]['true_cost']:.4f})"
                  + " | regret e-3 (r = smaller): soft " + f"{res[n][('reg_soft_r', E3['r_list'][0])]['mean']*1e3:.3f} hard+plug-in {res[n][('reg_hard_r_fb', E3['r_list'][0])]['mean']*1e3:.3f} plug-in {res[n]['reg_plugin']['mean']*1e3:.3f} SAA {res[n]['reg_saa']['mean']*1e3:.3f}")
    if ACC is not None:
        A(""); A("6. ACC -- accuracy of the REDUCED solver settings (d = 50 limits): regret per source, full vs reduced, in 1e-3")
        for m, rows in ACC.items():
            if m == "partial": continue
            for i, e in enumerate(rows): A(f"   {m:9s} law {i+1}: largest source regret full {e['full'].max()*1e3:.4f}, reduced {e['reduced'].max()*1e3:.4f}; max |difference| over sources {np.max(np.abs(e['full']-e['reduced']))*1e3:.5f}")
    if VX is not None:
        A(""); A("7. VX -- is the worst source of a law a vertex?  (d = 8, limits; d vertex sources + random sources per law)")
        for m, reg in VX.items():
            if m in ("partial", "laws", "d"): continue
            reg = np.asarray(reg); d = VX["d"]; v = reg[:, :d].max(1); a = reg.max(1)       # columns 0..d-1: vertex sources
            A(f"   {m:9s}: worst source is a vertex for {int(np.sum(v >= a - 1e-12))} of {len(a)} laws ({reg.shape[1]-d} random sources per law); largest excess of a random source over the worst vertex {np.max(a - v)*1e3:.4f}")
    if RT is not None and "rows" in RT:
        A(""); A("8. RT -- seconds per decision, (1 path / 50 paths batched); machine dependent")
        for row in RT["rows"]: A(f"   d={row['d']}: " + ", ".join(f"{k[0]} {row[(k[0], 1)]*1e3:.0f}/{row[(k[0], 50)]*1e3:.1f} ms" for k in row if k != "d" and k[1] == 1))

# ======================================================================================================================
# 6. DRIVER
# ======================================================================================================================
def make_all():
    L = []; A = L.append; made = []
    A("REPORT OF QUOTED NUMBERS -- written by nv_figures.py from results/*.npy.  Regrets and gaps in units of 1e-3 unless stated.")
    rep_constants(A)
    E1 = _load("E1")
    if E1: plot_E1(E1); rep_E1(A, E1); made.append("fig_E1_scaling")
    E4 = {d: _load(f"E4_d{d}") for d in _dims("E4")}; E4 = {d: o for d, o in E4.items() if o and "betas" in o}
    if E4: plot_gap(E4); plot_sens(E4); rep_E4(A, E4); made += ["fig_gap_beta", "fig_E4_sensitivity"]
    FN = _load("FN")
    if FN and FN.get("res"):
        table_FN(FN, "delta", "table_finite_n.tex"); table_FN(FN, "r", "table_finite_n_r.tex"); rep_FN(A, FN); made += ["table_finite_n", "table_finite_n_r"]
    dims = sorted(set(_dims("E2")) | set(_dims("E2L"))); E2 = {d: _load(f"E2_d{d}") for d in dims}; E2L = {d: _load(f"E2L_d{d}") for d in dims}
    full = lambda o: o is not None and all(m in o and len(o[m]) == len(o["saa"]) for m in E2_RULES) and len(o.get("Rmodel", {})) == 3 * len(o["saa"])
    for d in dims:
        if full(E2[d]): plot_E2(E2[d], d); made.append(f"fig_E2_d{d}")
        rep_E2(A, d, E2[d], E2L[d])
    if dims and full(E2[dims[-1]]):
        table_E2(E2[dims[-1]], E2L[dims[-1]], E2L[dims[0]], dims[-1], dims[0]); made.append("table_E2")
    E3 = _load("E3")
    if E3 and "cases" in E3: plot_E3(E3); made.append("fig_E3_modelclass")
    RT = _load("RT")
    if RT and "rows" in RT: table_RT(RT); made.append("table_runtime")
    rep_rest(A, E3, _load("ACC"), _load("VX"), RT)
    open(f"{RES}/report_numbers.txt", "w").write("\n".join(L) + "\n")
    print("written:", ", ".join(made + ["report_numbers.txt"]), f"(figures in {IMG}/, tables and report in {RES}/)")

if __name__ == "__main__":
    make_all()
