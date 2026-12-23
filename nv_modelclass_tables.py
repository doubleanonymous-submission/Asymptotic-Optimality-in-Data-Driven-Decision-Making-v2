"""Restricted model class (Section 5.3), experiment E3b.

    python nv_modelclass_tables.py            # run from the package folder (next to nv_core.py)

One rate r = 0.1 and the default penalty beta = alpha = 1;
    truths theta_lam = (1-lam) theta(7) + lam (theta(3)+theta(11))/2 with lam in LAM. 
Output: results_E3b/E3b.npy (computed only if absent), results_E3b/table_E3b_modelclass.tex, results_E3b/report_E3b.txt (numbers quoted in the text).

Rules:   soft    X*(z), g = Regret, rate function ENT on the curve Theta
         ML      argmin_x c(x, theta(mu_hat(z)))                (plug-in at the maximum-likelihood law)
         hard    hard rule with g = Regret if R(z) <= r, ML otherwise
         SAA     argmin_x c(x, z)                               (ignores the model class)
"""
import os, sys, numpy as np
import nv_core as nc
RES, OUT = "results_E3b", "results_E3b"
d, K, RATE, BETA, ALPHA, SEED = 20, 400, 0.1, 1.0, 1.0, 31
NG = [20, 50, 100, 200, 500, 2000]; LAM = [0.0, 0.2, 0.5, 1.0]
st = lambda a: dict(mean=float(np.mean(a)), sem=float(np.std(a, ddof=1) / np.sqrt(len(a))))
pct = lambda p: f"{100*p:.0f}" if p in (0.0, 1.0) or 0.005 <= p <= 0.995 else f"{100*p:.1f}"
f3 = lambda v: f"{1e3*v:.2f}"

def table_A():
    path = f"{RES}/E3.npy"
    if not os.path.exists(path): print("no", path); return
    o = np.load(path, allow_pickle=True).item(); r1, r2 = o["r_list"]; W, M = o["cases"]["well specified"], o["cases"]["misspecified"]
    L = [r"\begin{tabular}{r|rrrrr|rrrr}", r"\hline",
         r" & \multicolumn{5}{c|}{well specified, $\theta^\circ=\theta(7)$} & \multicolumn{4}{c}{misspecified, $R_\infty=%.3f$}\\" % o["R_inf"],
         r"$n$ & empty & soft & hard & ML & SAA & empty & empty$^\ast$ & soft & SAA\\", r"\hline"]
    for n in [10, 20, 50, 100, 500, 2000]:
        w, m = W[n], M[n]
        L.append(f"{n} & {pct(w[('illposed', r1)])} & {f3(w[('reg_soft_r', r1)]['mean'])} & {f3(w[('reg_hard_r_fb', r1)]['mean'])} & {f3(w['reg_plugin']['mean'])} & {f3(w['reg_saa']['mean'])}"
                 f" & {pct(m[('illposed', r1)])} & {pct(m[('illposed', r2)])} & {f3(m[('reg_soft_r', r1)]['mean'])} & {f3(m['reg_saa']['mean'])}\\\\")
    L += [r"\hline", r"\end{tabular}"]
    open(f"{OUT}/table_E3_modelclass.tex", "w").write("\n".join(L) + "\n"); print("\n".join(L))

def run_B():
    path = f"{RES}/E3b.npy"
    if os.path.exists(path): return np.load(path, allow_pickle=True).item()
    rng = np.random.default_rng(SEED); nv = nc.Newsvendor(d)
    mu = np.exp(np.linspace(np.log(0.3), np.log(18.0), 400)); Theta = nc.poisson_curve(d, mu); Cmin = nv.optimal_cost(Theta)
    pc = lambda m: nc.poisson_curve(d, np.array([m]))[0]; mix = 0.5 * pc(3.0) + 0.5 * pc(11.0)
    kw = dict(r=RATE, beta=BETA, alpha=ALPHA); out = dict(cfg=dict(d=d, K=K, r=RATE, beta=BETA, alpha=ALPHA, seed=SEED, NG=NG, LAM=LAM), lam={})
    for lam in LAM:
        th = (1 - lam) * pc(7.0) + lam * mix; TH = np.tile(th, (K, 1)); one = th[None]
        e = dict(R_inf=float(nc.kl_to_curve(one, Theta).min()), true_cost=float(nv.optimal_cost(one)[0]))
        for name, meth in [("ml", "plugin"), ("soft", "soft_r"), ("hard", "hard_r")]:      # decisions at the limit point z = theta
            x, _, fe = nc.decide_curve(nv, one, Theta, Cmin, meth, **kw); e["lim_" + name] = float(nv.regret(x, one)[0]) if fe[0] else np.nan
        e["lim_cert_c"] = float(nc.decide_curve(nv, one, Theta, Cmin, "soft_c", **kw)[1][0])
        Z = nc.empirical_measures(rng, TH, max(NG), NG)
        for n in NG:
            z = Z[n]; Rz = nc.kl_to_curve(z, Theta).min(-1); reg = lambda x: nv.regret(x, TH)
            xp = nc.decide_curve(nv, z, Theta, Cmin, "plugin")[0]; xs = nc.decide_curve(nv, z, Theta, Cmin, "soft_r", **kw)[0]
            xh, _, fe = nc.decide_curve(nv, z, Theta, Cmin, "hard_r", **kw); uc = nc.decide_curve(nv, z, Theta, Cmin, "soft_c", **kw)[1]
            xa = nc.decide(nv, z, "saa")[0]
            e[n] = dict(empty=float((Rz > RATE).mean()), soft=st(reg(xs)), ml=st(reg(xp)), hard=st(reg(np.where(fe, xh, xp))), saa=st(reg(xa)),
                        soft_minus_ml=st(reg(xs) - reg(xp)), soft_minus_saa=st(reg(xs) - reg(xa)), hard_minus_soft=st(reg(np.where(fe, xh, xp)) - reg(xs)),
                        max_dx=float(np.abs(xs - xp).max()), cert_c_median=float(np.median(uc)), R_median=float(np.median(Rz)),
                        cert_below_cost=float((uc < nv.cost(nc.decide_curve(nv, z, Theta, Cmin, "soft_c", **kw)[0], TH)).mean()))
        out["lam"][lam] = e; print("E3b lam", lam, "done")
    np.save(path, out, allow_pickle=True); return out

def table_B(o):
    """columns per law: empty, soft, hard (only if R_inf <= r: otherwise the hard set is empty in the limit and the completed
    hard rule is the ML plug-in), SAA"""
    E = [o["lam"][lam] for lam in LAM]; has_hard = [e["R_inf"] <= RATE for e in E]
    L = [r"\begin{tabular}{r|" + "|".join("rrrr" if h else "rrr" for h in has_hard) + "}", r"\hline",
         " & " + " & ".join(r"\multicolumn{%d}{c%s}{$R_\infty=%.3f$}" % (4 if h else 3, "|" if i < len(E) - 1 else "", e["R_inf"]) for i, (e, h) in enumerate(zip(E, has_hard))) + r"\\",
         "$n$ & " + " & ".join("empty & soft & hard & SAA" if h else "empty & soft & SAA" for h in has_hard) + r"\\", r"\hline"]
    cell = lambda q, h: f"{pct(q['empty'])} & {f3(q['soft']['mean'])} & " + (f"{f3(q['hard']['mean'])} & " if h else "") + f"{f3(q['saa']['mean'])}"
    for n in NG: L.append(f"{n} & " + " & ".join(cell(e[n], h) for e, h in zip(E, has_hard)) + r"\\")
    L.append(r"\hline")
    L.append(r"$\infty$ & " + " & ".join((f"0 & {f3(e['lim_soft'])} & {f3(e['lim_hard'])} & 0.00" if h else f"100 & {f3(e['lim_soft'])} & 0.00") for e, h in zip(E, has_hard)) + r"\\")
    L += [r"\hline", r"\end{tabular}"]
    open(f"{OUT}/table_E3b_modelclass.tex", "w").write("\n".join(L) + "\n"); print("\n".join(L))
    R = []
    for lam in LAM:
        e = o["lam"][lam]; R.append(f"lam={lam} R_inf={e['R_inf']:.4f} true optimal cost {e['true_cost']:.4f} | limits x1e3: soft {1e3*e['lim_soft']:.3f} ML {1e3*e['lim_ml']:.3f} hard {1e3*e['lim_hard']:.3f} | soft certificate (g=c) at the limit {e['lim_cert_c']:.3f}")
        for n in NG:
            q = e[n]; R.append(f"   n={n:5d} empty {q['empty']:.4f} | x1e3: soft {1e3*q['soft']['mean']:.3f}({1e3*q['soft']['sem']:.3f}) ML {1e3*q['ml']['mean']:.3f} hard {1e3*q['hard']['mean']:.3f} SAA {1e3*q['saa']['mean']:.3f}({1e3*q['saa']['sem']:.3f})"
                             f" | paired soft-ML {1e3*q['soft_minus_ml']['mean']:.3f}({1e3*q['soft_minus_ml']['sem']:.3f}) soft-SAA {1e3*q['soft_minus_saa']['mean']:.3f}({1e3*q['soft_minus_saa']['sem']:.3f}) hard-soft {1e3*q['hard_minus_soft']['mean']:.3f}({1e3*q['hard_minus_soft']['sem']:.3f})"
                             f" | max|x_soft-x_ML| {q['max_dx']:.3f} | median R(Z_n) {q['R_median']:.3f} median soft cert (g=c) {q['cert_c_median']:.3f} share cert<cost {q['cert_below_cost']:.3f}")
    open(f"{OUT}/report_E3b.txt", "w").write("\n".join(R) + "\n"); print("\n".join(R))

if __name__ == "__main__":
    os.makedirs(RES, exist_ok=True); os.makedirs(OUT, exist_ok=True)
    table_B(run_B())
