"""
paper_tables.py -- writes the tables of the paper and the run-time table from the stored
results.  It computes nothing: no solver is called and no random number is drawn.

Press Run in VS Code (or: python paper_tables.py).  
Paths are taken relative to this file, so the working directory does not matter.

INPUT  (written by nv_experiments.py, nv_modelclass_tables.py, nv_gauss_shift.py)
    results/FN.npy                               finite-sample rule
    results/E2_d50.npy, results/E2L_d50.npy, results/E2L_d8.npy     robust newsvendor (finite n and limits)
    results_E3b/E3b.npy                    parametric model class
    gauss_shift_results/E7.npy                   Gaussian two-asset problem with a biased source
    results/RT.npy                     run times (see RT_FILE below)

OUTPUT  (folder paper_tables/)
    table_finite_n.tex                     tab_finite_n               (numerics.tex)
    table_E2.tex                           tab_E2_limits              (appendix.tex)
    table_E3b_modelclass.tex               tab_modelclass             (numerics.tex)
    table_E7_gauss_shift_extended.tex      tab_gauss_shift            (numerics.tex)
    table_runtime.tex                      run times                  (not in the paper)
A table whose input file is missing is skipped with a message.
"""
import os
import numpy as np
from math import lgamma

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "paper_tables")
P = lambda *a: os.path.join(HERE, *a)

RT_FILE = P("results", "RT.npy")

DELTA = 0.05                     # confidence of the finite-sample table, r_n = log(1/delta)/n
RATE = 0.1                       # rate r of the model-class experiment
RHO_GAUSS = 1.0 / 6.0            # risk aversion in the Gaussian problem; x_theta = 1/2 + (theta_1 - theta_2)/(3 rho)
CENTRAL = 0.15                   # central laws of tab_gauss_shift: |x_theta - 1/2| <= 0.15
REG = r"\mathsf{Regret}"


def load(path):
    """stored result (a dict pickled into a 0-d numpy array, or an array of dicts), or None if the file does not exist"""
    if not os.path.exists(path):
        print(f"  missing: {os.path.relpath(path, HERE)}"); return None
    obj = np.load(path, allow_pickle=True)
    return obj.item() if getattr(obj, "shape", None) == () else obj


def sem(v):
    v = np.asarray(v, float); return float(v.std(ddof=1) / np.sqrt(v.size)) if v.size > 1 else float("nan")


def write(name, lines, source):
    with open(os.path.join(OUT, name), "w") as f:
        f.write(f"% {name}: written by paper_tables.py from {source}\n" + "\n".join(lines) + "\n")


# ======================================================================================================================
# 1. FINITE-SAMPLE RULE (tab_finite_n): fixed confidence r_n = log(1/delta)/n, beta = alpha = 1
# ======================================================================================================================
def b_plus(n, d, r, exact):
    """error term b^+_n = (a^+ + log(1 + n(log n + r + 1)))/n with a^+ = d log(n+1) (types) or a^+ = log C_{d,n}
    (exact constant, by polynomial convolution); same formula as nv_core.b_plus"""
    if exact:
        k = np.arange(n + 1)
        lg = np.where(k > 0, k * np.log(np.maximum(k, 1)) - k - np.array([lgamma(i + 1) for i in k]), 0.0)
        poly = np.array([1.0])
        for _ in range(d):
            poly = np.convolve(poly, np.exp(lg))[:n + 1]
        a = lgamma(n + 1) + n - n * np.log(n) + np.log(poly[n])
    else:
        a = d * np.log(n + 1.0)
    return (a + np.log(1.0 + n * (np.log(n) + r + 1.0))) / n


FN_ROWS = {8: [50, 100, 400, 1000, 2000], 50: [50, 100, 400, 1000, 2000], 200: [400, 1000, 2000, 5000]}   # n = 200 not shown

def table_finite_n(FN):
    res = FN["res"]; g = lambda d, n, rule, b=None: res.get((d, "delta", n, rule, b))
    cert = lambda e: "--" if e is None else f"{np.mean(e['u']):.3f}"
    reg = lambda e: "--" if e is None else f"{1e3 * np.mean(e['reg']):.2f}"
    L = [r"\begin{tabular}{rr|rr|rrr|rcr}", r"\hline",
         r"& & \multicolumn{2}{c|}{error term} & \multicolumn{3}{c|}{average certificate} & \multicolumn{3}{c}{average regret ($\times10^{-3}$)}\\",
         r"$d$ & $n$ & $b^{+,\mathsf{types}}_n$ & $b^{+,C_{d,n}}_n$ & $\off^{+,\mathsf{types}}_n$ & $\off^{+,C_{d,n}}_n$ & $\off^{\mathsf{hard}}_n$ & $\optimal{\dec}$ & $\dec^+_n$ with $b^{+,C_{d,n}}_n$ & hard\\",
         r"\hline"]
    for i, d in enumerate(FN_ROWS):
        if i > 0: L.append(r"\hline")
        for n in FN_ROWS[d]:
            rn = np.log(1.0 / DELTA) / n
            star, typ, C, hard = g(d, n, "star", 1.0), g(d, n, "plus_types", 1.0), g(d, n, "plus_C", 1.0), g(d, n, "hard_C")
            L.append(f"{d} & {n} & {b_plus(n, d, rn, False):.3f} & {b_plus(n, d, rn, True):.3f} & {cert(typ)} & {cert(C)} & {cert(hard)} & "
                     f"{reg(star)} & {reg(C)} & {reg(hard)}\\\\")
    L += [r"\hline", r"\end{tabular}"]
    write("table_finite_n.tex", L, "results/FN.npy")


# ======================================================================================================================
# 2. ROBUST NEWSVENDOR (tab_E2_limits): d = 50 at the largest n | d = 50 limits | d = 8 limits
# ======================================================================================================================
E2_ROWS = [("saa", "SAA"), ("kl_cv", "KL-DRO, tuned"), ("wass_cv", "Wasserstein-DRO, tuned"), ("rplugin", "robust plug-in"),
           ("hard_c", "hard rate-ball, $g=c$"), ("hard_r", f"hard rate-ball, $g={REG}$"),
           ("rhard_c", "hard RENT-ball, $g=c$"), ("rhard_r", f"hard RENT-ball, $g={REG}$"),
           ("soft_r1", rf"soft, $g={REG}$, $\alpha=\beta=1$"), ("rsoft_c", "soft RENT, $g=c$"),
           ("rsoft_r1", (f"soft RENT, $g={REG}$,", r"\quad $\alpha=\beta=1$")),
           ("rsoft_r5", (f"soft RENT, $g={REG}$,", r"\quad $\beta=5$, $\alpha=0.1$"))]      # two-line labels: multirow
LIMIT_IS_SAA = {"kl_cv", "wass_cv"}       # tuned radius r_n -> 0: the limit of the rule is SAA

def e2_cells(entry, saa):
    """finite n: entry["reg"] (laws, sources, paths); LSM per law = largest over sources of the mean over paths"""
    lsm = np.asarray(entry["reg"]).mean(2).max(1); lsm0 = np.asarray(saa["reg"]).mean(2).max(1)
    return [f"{1e3 * lsm.mean():.1f} ({1e3 * sem(lsm):.1f})", f"{1e3 * lsm.max():.1f}", f"{np.mean(lsm < lsm0 - 1e-9):.2f}"]

def e2l_cells(entry, saa):
    """limits: entry["regret"] (laws, sources); LSM per law = largest source regret"""
    lsm = np.asarray(entry["regret"]).max(1); lsm0 = np.asarray(saa["regret"]).max(1)
    return [f"{1e3 * lsm.mean():.1f}", f"{1e3 * lsm.max():.1f}", f"{np.mean(lsm < lsm0 - 1e-9):.2f}"]

def table_E2(E2, L50, L8):
    n = max(E2["saa"])
    L = [r"\begin{tabular}{lrrrrrrrrr}", r"\hline",
         rf" & \multicolumn{{3}}{{c}}{{$d=50$, $n={n}$}} & \multicolumn{{3}}{{c}}{{$d=50$, $n=\infty$}} & \multicolumn{{3}}{{c}}{{$d=8$, $n=\infty$}}\\",
         r"rule & mean & worst & win & mean & worst & win & mean & worst & win\\",
         r" & \gls{LSM} & law & & \gls{LSM}& law & & \gls{LSM}& law & \\", r"\hline"]
    for m, lab in E2_ROWS:
        cells = e2_cells(E2[m][n], E2["saa"][n])
        for Lim in (L50, L8):
            cells += e2l_cells(Lim["saa" if m in LIMIT_IS_SAA else m], Lim["saa"])
        if isinstance(lab, str):
            L.append(lab + " & " + " & ".join(cells) + r"\\")
        else:
            mr = [r"\multirow{2}{*}{" + c + "}" for c in cells]
            L += [lab[0], "  & " + " & ".join(mr[0:3]), "  & " + " & ".join(mr[3:6]), "  & " + " & ".join(mr[6:9]) + r"\\",
                  lab[1] + " & & & & & & & & & " + r"\\"]
    L += [r"\hline", r"\end{tabular}"]
    write("table_E2.tex", L, "results/E2_d50.npy, results/E2L_d50.npy, results/E2L_d8.npy")


# ======================================================================================================================
# 3. PARAMETRIC MODEL CLASS (tab_modelclass)
# ======================================================================================================================
E3B_HEAD = {0.0: "correct model", 0.2: "mild misspecif.", 0.5: "strong misspecif.", 1.0: "strong misspecif."}
pct = lambda p: f"{100 * p:.0f}" if p in (0.0, 1.0) or 0.005 <= p <= 0.995 else f"{100 * p:.1f}"
f2 = lambda v: f"{1e3 * v:.2f}"
num = lambda v: f"{v:.3f}".rstrip("0").rstrip(".")            # 0.000 -> 0, 0.200 -> 0.2, 0.042 -> 0.042

def table_E3b(o):
    lams = sorted(o["lam"]); E = [o["lam"][lam] for lam in lams]
    hard = [e["R_inf"] <= RATE for e in E]                                 # hard column only where the hard set is eventually nonempty
    ns = sorted(k for k in E[0] if isinstance(k, (int, np.integer)))
    sep = lambda i: "" if i == len(E) - 1 else ("||" if hard[i] and not hard[i + 1] else "|")
    span = lambda i: 4 if hard[i] else 3
    L = [r"\begin{tabular}{r|" + "".join(("rrrr" if h else "rrr") + sep(i) for i, h in enumerate(hard)) + "}", r"\hline",
         " & " + " & ".join(r"\multicolumn{%d}{c%s}{%s}" % (span(i), sep(i), E3B_HEAD.get(lam, "")) for i, lam in enumerate(lams)) + r"\\",
         " & " + " & ".join(r"\multicolumn{%d}{c%s}{$\obsdiv_\infty=%s%s\rate$}" % (span(i), sep(i), num(e["R_inf"]), "<" if h else ">")
                            for i, (e, h) in enumerate(zip(E, hard))) + r"\\",
         r" \hline",
         "$n$ & " + " & ".join("empty & soft & hard & SAA" if h else "empty & soft & SAA" for h in hard) + r"\\",
         " & " + " & ".join(r"\% &  & +ML & " if h else r"\% &  & " for h in hard) + r"\\", r"\hline"]
    for n in ns:
        L.append(f"{n} & " + " & ".join(f"{pct(e[n]['empty'])} & {f2(e[n]['soft']['mean'])} & " + (f"{f2(e[n]['hard']['mean'])} & " if h else "")
                                        + f"{f2(e[n]['saa']['mean'])}" for e, h in zip(E, hard)) + r"\\")
    L.append(r"\hline")
    L.append(r"$\infty$ & " + " & ".join((f"0 & {f2(e['lim_soft'])} & {f2(e['lim_hard'])} & 0.00" if h else f"100 & {f2(e['lim_soft'])} & 0.00")
                                          for e, h in zip(E, hard)) + r"\\")
    L += [r"\hline", r"\end{tabular}"]
    write("table_E3b_modelclass.tex", L, "results_E3b/E3b.npy")


# ======================================================================================================================
# 4. GAUSSIAN PROBLEM WITH A BIASED SOURCE (tab_gauss_shift)
# ======================================================================================================================
E7_ROWS = [("saa", r"\gls{SAA}"), ("rplugin", "robust plug-in"),
           ("soft_r1", r"soft non-robust, $g=\regret$, $\beta=\alpha=1$"),
           ("rsoft_r1", r"soft robust, $g=\regret$, $\beta=\alpha=1$"),
           ("rhard_r", r"hard robust, $g=\regret$")]

def table_E7(out, n_cols=(10, 100)):
    """largest-source regret (1e-3), average over laws, at two sample sizes and in the limit; in the limit also for the
    central and outer laws and for the worst law"""
    th = np.asarray(out["laws"]); xo = np.clip(0.5 + (th[:, 0] - th[:, 1]) / (3 * RHO_GAUSS), 0.0, 1.0)
    cen = np.abs(xo - 0.5) <= CENTRAL; f = lambda a: f"{1e3 * a:.1f}"
    L = [r"\begin{tabular}{l|rrr|rrr}", r"\hline",
         " & " + " & ".join(f"$n={n}$" for n in n_cols) + r" & $n=\infty$ & \multicolumn{3}{c}{$n=\infty$}\\",
         r" &  &  &  & central & outer & worst-law\\", r"\hline"]
    for m, lab in E7_ROWS:
        a = np.asarray(out["lim"][m]).max(1)
        L.append(lab + " & " + " & ".join(f(np.asarray(out["reg"][(m, n)]).max(1).mean()) for n in n_cols)
                 + f" & {f(a.mean())} & {f(a[cen].mean())} & {f(a[~cen].mean())} & {f(a.max())}" + r"\\")
    L += [r"\hline", r"\end{tabular}"]
    write("table_E7_gauss_shift_extended.tex", L, "gauss_shift_results/E7.npy")
    print(f"  tab_gauss_shift: {int(cen.sum())} central and {int((~cen).sum())} outer laws (caption: 60 and 40)")


# ======================================================================================================================
# 5. RUN TIMES (not in the paper)
# ======================================================================================================================
RT_ROWS = [("saa", "SAA"), ("kl", "KL-DRO"), ("wass", "Wasserstein-DRO"), ("hard_c", "hard rate-ball, $g=c$"), ("soft_c", "soft, $g=c$"),
           ("hard_r", f"hard rate-ball, $g={REG}$"), ("soft_r", f"soft, $g={REG}$")]

def table_runtime(RT):
    rows = list(RT["rows"]) if isinstance(RT, dict) else list(RT)
    def cell(row, key):
        a, b = row.get((key, 1), np.nan), row.get((key, 50), np.nan)
        return "--" if np.isnan(a) else f"{1e3 * a:.0f} / " + ("--" if np.isnan(b) else f"{1e3 * b:.1f}")
    L = [r"\begin{tabular}{l" + "r" * len(rows) + "}", r"\hline",
         "method / $d$ & " + " & ".join(str(row["d"]) for row in rows) + r"\\", r"\hline"]
    for key, lab in RT_ROWS:
        L.append(lab + " & " + " & ".join(cell(row, key) for row in rows) + r"\\")
    L += [r"\hline", r"\end{tabular}"]
    write("table_runtime.tex", L, os.path.relpath(RT_FILE, HERE))


# ======================================================================================================================
# 6. DRIVER
# ======================================================================================================================
def main():
    os.makedirs(OUT, exist_ok=True); written = []
    jobs = [("table_finite_n.tex", table_finite_n, [P("results", "FN.npy")]),
            ("table_E2.tex", table_E2, [P("results", "E2_d50.npy"), P("results", "E2L_d50.npy"), P("results", "E2L_d8.npy")]),
            ("table_E3b_modelclass.tex", table_E3b, [P("results_E3b", "E3b.npy")]),
            ("table_E7_gauss_shift_extended.tex", table_E7, [P("gauss_shift_results", "E7.npy")]),
            ("table_runtime.tex", table_runtime, [RT_FILE])]
    for name, make, paths in jobs:
        data = [load(p) for p in paths]
        if any(x is None for x in data):
            print(f"  skipped {name}"); continue
        make(*data); written.append(name)
    print("written to paper_tables/: " + ", ".join(written))


if __name__ == "__main__":
    main()
