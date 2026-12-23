"""
paper_figures.py -- draws every figure of Section 5 (numerics) of the paper from the stored results.
It computes nothing: no solver is called and no random number is drawn.

Press Run in VS Code (or: python paper_figures.py).  
Paths are taken relative to this file, so the working directory does not matter.

INPUT  (written by nv_experiments.py and nv_gauss.py)
    results/E4_d8.npy, results/E4_d50.npy      consistency gap and sensitivity in (beta, r)
    results/E1.npy                             scaling in d
    results/E2_d50.npy                         robust newsvendor at d = 50
    gauss_results/E6.npy                       Gaussian two-asset control

OUTPUT  (folder paper_figures/)
    fig_gap_beta.pdf          fig_plot_newsvendor_GapBeta
    fig_E4_sensitivity.pdf    fig_plot_sensitivity
    fig_E1_scaling.pdf        fig_plot_newsvendor_average_regrets
    fig_E2_d50.pdf            fig_plot_robust_newsvendor
    fig_E6_gauss.pdf          fig_plot_gauss
    all_figures.pdf           all of the above, one per page, for a quick check
A figure whose input file is missing is skipped with a message.
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
GRES = os.path.join(HERE, "gauss_results")
OUT = os.path.join(HERE, "paper_figures")

# ======================================================================================================================
# 0. CONSTANTS AND STYLE
# ======================================================================================================================
RATE, R_CONT, P_SELL, RHO_T = 0.1, 0.2, 1.65, 0.02          # as in nv_experiments.py / nv_core.py
LAMBDA = P_SELL ** 2 / (8 * RHO_T)                           # consistency threshold of the newsvendor, 17.02

LW, LW_THIN, MS = 0.9, 0.7, 2.5                               # line widths (main, secondary) and marker size
plt.rcParams.update({"font.size": 8, "axes.grid": True, "grid.alpha": 0.3, "legend.fontsize": 7,
                     "figure.dpi": 150, "lines.linewidth": LW, "lines.markersize": MS})
FS_LEG_SENS, FS_LEG_E1, FS_LEG_E2 = 7.0, 7.3, 8.0  # legend font sizes: same printed size as in fig_gap_beta at the widths used in the tex
EB = dict(capsize=1.5, elinewidth=0.5, capthick=0.5)          # error bar style
LEG = dict(handlelength=3.5, numpoints=1, frameon=False)      # legend: long handles so that solid and dashed differ

REG = r"\mathsf{Regret}"
STYLE = {  # rule -> (label, color, linestyle, marker)
    "saa":      ("SAA (plug-in)",                          "tab:red",    "-",  "o"),
    "hard_c":   ("hard rate-ball, $g=c$",                  "tab:gray",   "--", "s"),
    "hard_r":   (rf"hard rate-ball, $g={REG}$",            "tab:gray",   "-",  "s"),
    "kl_chi2":  (r"KL-DRO, $\chi^2$-calibrated",           "tab:brown",  "--", "v"),
    "kl_cv":    ("KL-DRO, tuned radius",                   "tab:orange", "-",  "v"),
    "wass_cv":  ("Wasserstein-DRO, tuned radius",          "tab:blue",   "-",  "^"),
    "soft_c1":  (r"soft, $g=c$, $\beta=\alpha=1$",         "tab:green",  "--", "D"),
    "soft_r1":  (rf"soft, $g={REG}$, $\beta=\alpha=1$",    "tab:green",  "-",  "D"),
    "soft_r5":  (rf"soft, $g={REG}$, $\beta=\alpha=5$",    "tab:olive",  "-",  "d"),
    "rplugin":  ("robust plug-in",                         "tab:cyan",   "-",  "o"),
    "rhard_c":  ("hard RENT-ball, $g=c$",                  "black",      "--", "s"),
    "rhard_r":  (rf"hard RENT-ball, $g={REG}$",            "black",      "-",  "s"),
    "rsoft_c":  (r"soft RENT, $g=c$, $\beta=\alpha=1$",   "tab:green",  "--", "P"),
    "rsoft_r1": (rf"soft RENT, $g={REG}$, $\beta=\alpha=1$",          "tab:green",  "-", "P"),
    "rsoft_r5": (rf"soft RENT, $g={REG}$, $\beta=5$, $\alpha=0.1$",   "tab:pink",   "-", "X"),
}
# SAA stands for the rules whose curves coincide with it; this is said in its legend entry
# (one legend row per line, so that the rows of all legend columns stay aligned)
SAA_E1 = ["SAA (plug-in)", r"($\approx$ Wasserstein-DRO, tuned radius)"]
SAA_E2 = ["SAA (plug-in)", r"($\approx$ Wasserstein-DRO, tuned radius &", rf"soft, $g={REG}$, $\beta=\alpha=1$)"]


def handle(m, label=None):
    """legend handle of a rule: line with one marker, no error bar"""
    lab, col, ls, mk = STYLE[m]
    return Line2D([], [], color=col, ls=ls, lw=LW, marker=mk, ms=MS + 0.5, label=label or lab)


def split_legend(fig, rules, saa_lines, ncol, below_saa=(), rows=3, fontsize=7):
    """one legend below the figure, three rows.  First column: SAA, the further lines of its label as entries without
    a symbol, then the rules in below_saa; the other rules in ncol further columns.  (matplotlib fills the legend
    column by column; entries without a symbol complete the first column.)"""
    blank = lambda text="": Line2D([], [], alpha=0.0, label=text)
    first = [handle("saa", saa_lines[0])] + [blank(t) for t in saa_lines[1:]] + [handle(m) for m in below_saa]
    hs = first + [blank() for _ in range(rows - len(first))] + [handle(m) for m in rules if m != "saa" and m not in below_saa]
    fig.legend(handles=hs, labels=[h.get_label() for h in hs], loc="lower center",
               ncol=ncol + 1, fontsize=fontsize, columnspacing=1.2, **LEG)


def plain_log_ticks(ax, lo, hi):
    """log y-axis between lo and hi with at least three plain-number tick labels (no 10^k notation)"""
    ax.set_ylim(lo, hi)
    for cand in ([1, 2, 5, 10, 20, 50, 100, 200, 500], [1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 70, 100, 150, 200, 300, 500],
                 [1, 1.5, 2, 2.5, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60, 80, 100, 120, 150, 200, 300]):
        t = [v for v in cand if lo <= v <= hi]
        if len(t) >= 3: break
    ax.yaxis.set_major_locator(FixedLocator(t)); ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))


def load(path):
    """stored result (a dict pickled into a 0-d numpy array), or None if the file does not exist"""
    if not os.path.exists(path):
        print(f"  missing: {os.path.relpath(path, HERE)}"); return None
    obj = np.load(path, allow_pickle=True)
    return obj.item() if getattr(obj, "shape", None) == () else obj


def sem(v):
    v = np.asarray(v, float); return float(v.std(ddof=1) / np.sqrt(v.size)) if v.size > 1 else float("nan")


def beta_certified(r, Lam=LAMBDA):
    """smallest beta with beta + exp(-beta r) >= Lambda (Corollary 2.13 with alpha = beta)"""
    b = np.linspace(1e-3, 2 * Lam, 200000); return float(b[np.argmax(b + np.exp(-b * r) >= Lam)])


# ======================================================================================================================
# 1. CONSISTENCY GAP OVER LAWS (fig_gap_beta)
# ======================================================================================================================
def fig_gap(E4):
    """rows = objective (shared y-axis per row), columns = d; mean over laws (solid) and 90% quantile (dashed);
    the certified threshold exists for g = Regret only and is drawn there."""
    D = sorted(E4)
    fig, axes = plt.subplots(2, len(D), figsize=(3.0 * len(D), 3.5), sharex=True, sharey="row", squeeze=False)
    for row, (g, ttl, lin) in enumerate([("soft_r", rf"$g={REG}$", 1e-6), ("soft_c", r"$g=c$", 1e-5)]):
        for col, d in enumerate(D):
            ax = axes[row, col]; betas = E4[d]["betas"]; gaps = E4[d]["gaps"]
            for r, c in zip(sorted({k[1] for k in gaps}), ["tab:blue", "tab:green", "tab:orange"]):
                ax.plot(betas, gaps[(g, r, "mean")], color=c, lw=LW, marker="o", ms=2.0, label=f"$r={r:g}$")
                ax.plot(betas, gaps[(g, r, "q90")], color=c, ls="--", lw=LW_THIN)
            if g == "soft_r":                       # beta = alpha = Lambda certifies consistency for every r > 0 (alpha + e^{-beta r} >= Lambda)
                ax.axvline(LAMBDA, color="k", lw=0.8, ls=":", label=rf"certified $\beta=\Lambda={LAMBDA:.2f}$ (every $r$)" if col == 0 else None)
            ax.set_xscale("log"); ax.set_yscale("symlog", linthresh=lin); ax.set_ylim(bottom=0)
            ax.set_title(ttl + f", $d={d}$", fontsize=8, pad=3)
            if row == 1: ax.set_xlabel(r"$\beta$")
            if col == 0: ax.set_ylabel("consistency gap")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=7, frameon=False, handlelength=3.0)
    fig.tight_layout(rect=[0, 0.05, 1, 1], h_pad=0.6)
    return fig


# ======================================================================================================================
# 2. SENSITIVITY IN (beta, r) (fig_E4_sensitivity)
# ======================================================================================================================
def fig_sens(E4):
    """average regret of the soft rule as a function of beta = alpha, in units of 1e-3; rows = d, columns = n;
    own y-axis in each panel. Color = objective, line style = rate r; red = SAA; dash-dot = certified beta at r = 0.1."""
    SC = 1e3
    COL = {"soft_r": "tab:green", "soft_c": "tab:orange"}
    STY = {0.1: dict(ls="-", lw=1.0, marker="o", ms=2.0, zorder=3),
           0.01: dict(ls="--", lw=0.8, zorder=2),
           1.0: dict(ls=":", lw=1.0, zorder=2)}
    D = sorted(E4)
    ns = sorted({k[0] for k in E4[D[0]] if isinstance(k, tuple) and len(k) == 2 and k[1] == "saa"})[:2]
    fig, axes = plt.subplots(len(D), len(ns), figsize=(6.0, 1.75 * len(D) + 0.55), sharex=True, sharey=False, squeeze=False)
    bc = beta_certified(RATE)
    for row, d in enumerate(D):
        betas = np.asarray(E4[d]["betas"])
        for col, n in enumerate(ns):
            ax = axes[row, col]; saa = SC * float(np.mean(E4[d][(n, "saa")]))
            ax.axhline(saa, color="tab:red", lw=1.0, zorder=1)
            ax.axvline(bc, color="0.35", lw=0.8, ls="-.", zorder=1)
            keys = []
            for g in ("soft_c", "soft_r"):
                for r in (0.01, 1.0, 0.1):                                  # default rate drawn last, on top
                    if (n, g, r) in E4[d]:
                        ax.plot(betas, SC * np.asarray(E4[d][(n, g, r)]), color=COL[g], **STY[r]); keys.append((n, g, r))
            ax.set_xscale("log"); ax.set_yscale("log")
            ax.set_title(f"$d={d}$, $n={n}$", fontsize=8, pad=2)
            if row == len(D) - 1: ax.set_xlabel(r"$\beta$")
            if col == 0: ax.set_ylabel(r"average regret ($\times10^{-3}$)")
            lo = min(SC * min(np.min(np.asarray(E4[d][k])) for k in keys), saa) / 1.03          # y-range and ticks per panel
            hi = max(SC * max(np.max(np.asarray(E4[d][k])) for k in keys), saa) * 1.03
            ax.set_ylim(lo, hi)
            for cand in ([1, 1.5, 2, 3, 4, 5, 7, 10, 15, 20, 30], [1.6, 1.8, 2, 2.2, 2.4, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14],
                         [x / 10 for x in range(10, 200, 5)]):
                t = [v for v in cand if lo <= v <= hi]
                if len(t) >= 3: break
            ax.yaxis.set_major_locator(FixedLocator(t)); ax.yaxis.set_minor_locator(NullLocator())
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    nz = lambda s: {k: v for k, v in s.items() if k != "zorder"}
    handles = [Line2D([], [], color=COL["soft_r"], lw=1.2), Line2D([], [], color=COL["soft_c"], lw=1.2),
               Line2D([], [], color="0.3", **nz(STY[0.1])), Line2D([], [], color="0.3", **nz(STY[0.01])),
               Line2D([], [], color="0.3", **nz(STY[1.0])),
               Line2D([], [], color="tab:red", lw=1.0), Line2D([], [], color="0.35", lw=0.8, ls="-.")]
    labels = [rf"$g={REG}$", r"$g=c$", r"$r=0.1$", r"$r=0.01$", r"$r=1$", "SAA", rf"certified $\beta={bc:.2f}$ ($r=0.1$)"]
    fig.legend(handles, labels, loc="lower center", ncol=7, frameon=False, fontsize=FS_LEG_SENS, handlelength=2.2,
               columnspacing=1.0, handletextpad=0.5)
    fig.tight_layout(rect=[0, 0.06, 1, 1], h_pad=0.4, w_pad=0.4)
    return fig


# ======================================================================================================================
# 3. SCALING IN d (fig_E1_scaling)
# ======================================================================================================================
E1_RULES = ["saa", "hard_c", "hard_r", "kl_chi2", "kl_cv", "soft_c1", "soft_r1", "soft_r5"]   # Wasserstein = SAA, see SAA_E1

def fig_E1(E1):
    D = sorted(k for k in E1 if isinstance(k, (int, np.integer)))
    fig, axes = plt.subplots(1, len(D), figsize=(2.6 * len(D), 3.1)); axes = np.atleast_1d(axes)
    for ax, d in zip(axes, D):
        for m in E1_RULES:
            if not E1[d].get(m): continue
            ns = sorted(E1[d][m]); _, col, ls, mk = STYLE[m]
            ax.errorbar(ns, [E1[d][m][n]["mean"] for n in ns], yerr=[E1[d][m][n]["sem"] for n in ns],
                        color=col, ls=ls, marker=mk, lw=LW, ms=MS, zorder=4 if m == "saa" else 3, **EB)
        ax.set_xscale("log"); ax.set_yscale("symlog", linthresh=1e-4); ax.set_ylim(bottom=0)
        ax.set_xlabel("sample size $n$"); ax.set_title(f"$d={d}$")
    axes[0].set_ylabel("average regret")
    split_legend(fig, E1_RULES, SAA_E1, ncol=2, below_saa=["kl_chi2"], fontsize=FS_LEG_E1)
    fig.tight_layout(rect=[0, 0.21, 1, 1])
    return fig


# ======================================================================================================================
# 4. ROBUST NEWSVENDOR (fig_E2_d50)
# ======================================================================================================================
E2_RULES = ["saa", "kl_cv", "rplugin", "hard_c", "hard_r", "rhard_c", "rhard_r", "rsoft_c", "rsoft_r1", "rsoft_r5"]
# not drawn, since they coincide with SAA (see SAA_E2): wass_cv, soft_r1

def e2_stats(entry):
    """entry["reg"]: (laws, sources, paths) regret at the nominal law.  LSM of a law = largest over sources of the mean
    over paths.  Standard errors are over the laws (the laws are independent; sources and paths of one law are not)."""
    reg = np.asarray(entry["reg"]); lsm = reg.mean(2).max(1); per_law = reg.mean((1, 2))
    return dict(lsm_mean=lsm.mean(), lsm_sem=sem(lsm), lsm_max=lsm.max(), all_mean=reg.mean(), all_sem=sem(per_law))

def fig_E2(E2):
    ns = sorted(E2["saa"])
    S = {m: {n: e2_stats(E2[m][n]) for n in ns} for m in E2_RULES}
    SC = 1e3                                                          # regrets in units of 1e-3 (as in the text and tab_E2_limits)
    fig, axes = plt.subplots(1, 4, figsize=(10.4, 3.6))
    U = r" ($\times10^{-3}$)"
    panels = [("lsm_mean", "lsm_sem", "mean LSM" + U), ("lsm_max", None, "worst-law LSM" + U),
              ("all_mean", "all_sem", "mean over all laws, sources and paths" + U)]
    for ax, (key, err, ttl) in zip(axes[:3], panels):
        for m in E2_RULES:
            _, col, ls, mk = STYLE[m]
            ax.errorbar(ns, [SC * S[m][n][key] for n in ns], yerr=[SC * S[m][n][err] for n in ns] if err else None,
                        color=col, ls=ls, marker=mk, lw=LW, ms=MS, zorder=4 if m == "saa" else 3, **EB)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("sample size $n$"); ax.set_title(ttl, fontsize=8)
        v = [SC * (S[m][n][key] + (S[m][n][err] if err else 0)) for m in E2_RULES for n in ns]
        w = [SC * (S[m][n][key] - (S[m][n][err] if err else 0)) for m in E2_RULES for n in ns]
        plain_log_ticks(ax, min(w) / 1.1, max(v) * 1.1)
    ax = axes[3]; ns_R = sorted({n for n, _ in E2["Rmodel"]})
    for Rm, lab, col, mk in [(R_CONT / 2, "$R/2$", "tab:blue", "v"), (R_CONT, "$R$ (true)", "tab:green", "P"), (2 * R_CONT, "$2R$", "tab:orange", "^")]:
        y = [SC * e2_stats(E2["Rmodel"][(n, Rm)])["lsm_mean"] for n in ns_R]; allR = locals().get("allR", []) + y
        ax.plot(ns_R, y, color=col, marker=mk, lw=LW, ms=MS, label="assumed " + lab)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("sample size $n$")
    plain_log_ticks(ax, min(allR) / 1.1, max(allR) * 1.6)
    ax.set_title(rf"soft RENT, $g={REG}$," + "\n" + rf"$\beta=\alpha=1$: mean LSM" + U, fontsize=8)
    ax.legend(fontsize=7, handlelength=2.5, loc="upper right")
    split_legend(fig, E2_RULES, SAA_E2, ncol=3, fontsize=FS_LEG_E2)
    fig.tight_layout(rect=[0, 0.23, 1, 1], w_pad=0.6)
    return fig


# ======================================================================================================================
# 5. GAUSSIAN TWO-ASSET CONTROL (fig_E6_gauss)
# ======================================================================================================================
E6_STYLE = {"saa": ("SAA", "tab:red", "-", "o"),
            "hard_c": ("hard, $g=c$", "black", "--", "s"),
            "hard_r": (rf"hard, $g={REG}$", "black", "-", "s"),
            "soft_c1": (r"soft, $g=c$, $\beta=\alpha=1$", "tab:green", "--", "D"),
            "soft_c5": (r"soft, $g=c$, $\beta=\alpha=5$", "tab:orange", "--", "d"),
            "soft_r1": (rf"soft, $g={REG}$, $\beta=\alpha=1$", "tab:green", "-", "D")}

def fig_E6(out):
    betas = out["betas"]; ns = out["NG"]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9))
    ax = axes[0]
    for g, col, lab in [("soft_r", "tab:green", rf"$g={REG}$"), ("soft_c", "tab:purple", r"$g=c$")]:
        ax.plot(betas, out["gap"][(g, "mean")], color=col, lw=LW, marker="o", ms=2.0, label=lab + ", mean")
        ax.plot(betas, out["gap"][(g, "q90")], color=col, ls="--", lw=LW_THIN, label=lab + ", 90% quantile")
    ax.axvline(out["beta_cert"], color="k", lw=0.8, ls=":", label="certified (Cor.)")
    ax.set_xscale("log"); ax.set_yscale("symlog", linthresh=1e-5); ax.set_ylim(bottom=0)
    ax.set_xlabel(r"$\beta$"); ax.set_ylabel("consistency gap"); ax.set_title("$r=0.1$", fontsize=8)
    hl = [Line2D([], [], color="tab:green", lw=LW), Line2D([], [], color="tab:purple", lw=LW),
          Line2D([], [], color="0.3", lw=LW, marker="o", ms=2.0), Line2D([], [], color="0.3", ls="--", lw=LW_THIN),
          Line2D([], [], color="k", lw=0.8, ls=":")]
    ax.legend(hl, [rf"$g={REG}$", r"$g=c$", "mean", "90% quantile", "certified (Cor.)"], fontsize=6, handlelength=2.6,
              loc="lower left", borderaxespad=0.3, framealpha=0.9, labelspacing=0.3)
    ax = axes[1]; hs = []
    for m in [k for k in E6_STYLE if k in out["rules"]]:
        lab, col, ls, mk = E6_STYLE[m]
        ax.errorbar(ns, [out["reg"][(m, n)][0] for n in ns], yerr=[out["reg"][(m, n)][1] for n in ns],
                    color=col, ls=ls, marker=mk, lw=LW, ms=MS, zorder=4 if m == "soft_c5" else 3, **EB)
        hs.append(Line2D([], [], color=col, ls=ls, lw=LW, marker=mk, ms=MS + 0.5, label=lab))
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("sample size $n$"); ax.set_ylabel("average regret"); ax.set_title("$r=0.1$", fontsize=8)
    ax.legend(handles=hs, loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=6.5, **LEG)
    fig.tight_layout(w_pad=1.5)
    return fig


# ======================================================================================================================
# 6. DRIVER
# ======================================================================================================================
CENTERED = {"fig_E6_gauss"}       # legend on the right: add white space on the left so that the plots are centered

def centered_bbox(fig):
    """tight bounding box (inches), widened on one side so that its center is the center of the plot frames"""
    from matplotlib.transforms import Bbox
    fig.canvas.draw(); r = fig.canvas.get_renderer()
    tb = fig.get_tightbbox(r)                                          # inches
    fr = Bbox.union([ax.get_window_extent(r) for ax in fig.axes]).transformed(fig.dpi_scale_trans.inverted())
    c = 0.5 * (fr.x0 + fr.x1); half = max(c - tb.x0, tb.x1 - c)
    return Bbox([[c - half, tb.y0], [c + half, tb.y1]])


def main():
    os.makedirs(OUT, exist_ok=True)
    E4 = {d: load(os.path.join(RES, f"E4_d{d}.npy")) for d in (8, 50)}
    E4 = {d: v for d, v in E4.items() if v is not None}
    jobs = [("fig_gap_beta", fig_gap, E4 or None),
            ("fig_E4_sensitivity", fig_sens, E4 or None),
            ("fig_E1_scaling", fig_E1, load(os.path.join(RES, "E1.npy"))),
            ("fig_E2_d50", fig_E2, load(os.path.join(RES, "E2_d50.npy"))),
            ("fig_E6_gauss", fig_E6, load(os.path.join(GRES, "E6.npy")))]
    written = []
    with PdfPages(os.path.join(OUT, "all_figures.pdf")) as book:
        for name, draw, data in jobs:
            if data is None:
                print(f"  skipped {name}"); continue
            fig = draw(data)
            box = centered_bbox(fig) if name in CENTERED else "tight"
            fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches=box, pad_inches=0.02)
            fig.suptitle(name + ".pdf", fontsize=7, x=0.01, ha="left", color="0.4")
            book.savefig(fig, bbox_inches=box, pad_inches=0.1); plt.close(fig); written.append(name)
    print("written to paper_figures/: " + ", ".join(n + ".pdf" for n in written) + ", all_figures.pdf")


if __name__ == "__main__":
    main()
