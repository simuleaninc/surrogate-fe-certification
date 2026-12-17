"""Result figures (black/gray) from conformal_analysis outputs.  usage: python make_figs.py RESDIR TAG ALLOW"""
import sys, os, json, numpy as np, pandas as pd, matplotlib.pyplot as plt
from figstyle import *

res, tag, S = sys.argv[1], sys.argv[2], float(sys.argv[3])
os.makedirs("figs", exist_ok=True)
_eb = plt.Axes.errorbar
def _ebc(self, x, y, yerr=None, **k):
    if yerr is not None: yerr = [np.clip(np.asarray(e, float), 0, None) for e in yerr]
    return _eb(self, x, y, yerr=yerr, **k)
plt.Axes.errorbar = _ebc
ex = pd.read_csv(os.path.join(res, "exchangeable_summary.csv"))
LCN = {"ver": "Vertical", "hor": "Horizontal", "dia": "Diagonal", "tor": "Torsion"}
SCH = [("cp", "marginal", "CP, marginal", "-", "o", "white"), ("cp", "lc", "CP, load case", "-", "s", "black"),
       ("cp", "lc_kt", r"CP, load case $\times K_t$ class", "--", "^", "black"), ("crc", "lc", "CRC, load case", ":", "D", "0.5"), ("lab", "lc", "Outcome-conditional, load case", "-.", "v", "0.8")]

# ---- Fig: automation and P(pass | true fail) vs alpha -------------------------------------------
fig, axs = plt.subplots(2, 2, figsize=(W2 * 0.78, W2 * 0.62), sharex=True)
for j, model in enumerate(["pointnet", "gboost"]):
    for rule, sch, lab, ls, mk, mf in SCH:
        d = ex[(ex.model == model) & (ex.rule == rule) & (ex.scheme == sch) & (ex.allow == S)].sort_values("alpha")
        axs[0, j].errorbar(d.alpha, d.automation_mean, yerr=[d.automation_mean - d.automation_p05, d.automation_p95 - d.automation_mean],
                           ls=ls, marker=mk, mfc=mf, mec="black", color="black", ms=3.5, lw=0.8, elinewidth=0.5, capsize=1.5, label=lab)
        axs[1, j].errorbar(d.alpha, d.false_safe_given_fail_mean, yerr=[d.false_safe_given_fail_mean - d.false_safe_given_fail_p05,
                           d.false_safe_given_fail_p95 - d.false_safe_given_fail_mean], ls=ls, marker=mk, mfc=mf, mec="black", color="black",
                           ms=3.5, lw=0.8, elinewidth=0.5, capsize=1.5)
    axs[1, j].plot([0.005, 0.11], [0.005, 0.11], color="0.6", lw=0.6)
    axs[0, j].set_title("(%s) %s" % ("ab"[j], {"pointnet": "Point-cloud network", "gboost": "Gradient boosting"}[model]), loc="left")
    axs[1, j].set_title("(%s)" % "cd"[j], loc="left")
    axs[1, j].set_xlabel(r"Risk level $\alpha$"); axs[1, j].set_xscale("log"); axs[1, j].set_xticks([0.01, 0.02, 0.05, 0.1])
    axs[1, j].set_xticklabels(["0.01", "0.02", "0.05", "0.10"]); axs[1, j].minorticks_off()
    axs[0, j].set_ylim(0, 1); axs[1, j].set_yscale("log"); axs[1, j].set_ylim(1e-3, 1)
axs[0, 0].set_ylabel("Certified automation rate"); axs[1, 0].set_ylabel(r"$P(\mathrm{pass}\mid y>S)$")
h, l = axs[0, 0].get_legend_handles_labels()
fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.legend(h, l, loc="upper center", ncol=3, fontsize=6.3, bbox_to_anchor=(0.5, 1.0), handlelength=3)
save(fig, "figs/Figure_auto_%s" % tag)

# ---- Fig: per-class coverage, marginal vs Mondrian -------------------------------------------------
cls = [c for c in ex.columns if c.startswith("covcls_") and c.endswith("_mean")]
if cls:
    fig, ax = plt.subplots(figsize=(W15, W1 * 0.62))
    keys = sorted(int(c.split("_")[1]) for c in cls)
    for k, (rule, sch, lab, ls, mk, mf) in enumerate(SCH[:3]):
        d = ex[(ex.model == "pointnet") & (ex.rule == rule) & (ex.scheme == sch) & (ex.allow == S) & (ex.alpha == 0.05)].iloc[0]
        x = np.arange(len(keys)) + (k - 1) * 0.22
        ax.errorbar(x, [d["covcls_%d_mean" % q] for q in keys],
                    yerr=[[d["covcls_%d_mean" % q] - d["covcls_%d_p05" % q] for q in keys], [d["covcls_%d_p95" % q] - d["covcls_%d_mean" % q] for q in keys]],
                    fmt=mk, mfc=mf, mec="black", ecolor="black", ms=3.2, elinewidth=0.5, capsize=1.2, label=lab)
    ax.axhline(0.95, color="black", lw=0.6, ls="--")
    ax.set_xticks(range(len(keys))); ax.set_xticklabels(["%s\n%s" % (["V", "H", "D", "T"][q // 3], ["low", "mid", "high"][q % 3]) for q in keys], fontsize=6)
    ax.set_ylabel(r"Coverage $P(y\leq\gamma_{AI}\hat y\mid c)$"); ax.set_xlabel(r"Class $c$ (load case, $K_t$ tertile)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=6.3, ncol=3, handletextpad=0.3)
    save(fig, "figs/Figure_classcov_%s" % tag)

# ---- Fig: gamma_AI vs alpha by load case ---------------------------------------------------------------
g = pd.read_csv(os.path.join(res, "gamma.csv"))
g = g[(g.model == "pointnet") & (g.ktc == -1)].groupby(["alpha", "lc"]).gamma.agg(["mean", "min", "max"]).reset_index()
fig, ax = plt.subplots(figsize=(W1, W1 * 0.72))
for i, lc in enumerate(["ver", "hor", "dia", "tor"]):
    d = g[g.lc == lc].sort_values("alpha")
    ax.errorbar(d.alpha, d["mean"], yerr=[d["mean"] - d["min"], d["max"] - d["mean"]], color="black", ls=LINES[i], marker=MARKERS[i],
                mfc=["black", "white", "0.6", "white"][i], mec="black", ms=3.2, lw=0.8, elinewidth=0.5, capsize=1.2, label=LCN[lc])
ax.set_xscale("log"); ax.set_xticks([0.01, 0.05, 0.1]); ax.set_xticklabels(["0.01", "0.05", "0.10"]); ax.minorticks_off()
ax.set_xlabel(r"Risk level $\alpha$"); ax.set_ylabel(r"$\gamma_{AI}$"); ax.legend(fontsize=6)
save(fig, "figs/Figure_gamma_%s" % tag)

# ---- Fig: shift (coverage and automation vs N target FE runs) -----------------------------------------
sh = pd.read_csv(os.path.join(res, "shift_summary.csv"))
tg = [t for t in ["ood_latent", "ood_performance", "simjeb"] if t in set(sh.target)]
fig, axs = plt.subplots(1, 2, figsize=(W2 * 0.78, W1 * 0.62))
for i, t in enumerate(tg):
    d = sh[(sh.model == "pointnet") & (sh.rule == "cp") & (sh.scheme == "lc") & (sh.target == t)].sort_values("N")
    d = d[d.N != 10]
    lab = {"ood_latent": "DeepJEB OOD-latent", "ood_performance": "DeepJEB OOD-performance", "simjeb": "SimJEB"}[t]
    for ax, col in zip(axs, ["coverage_upper", "automation"]):
        ax.errorbar(d.N, d[col + "_mean"], yerr=[d[col + "_mean"] - d[col + "_p05"], d[col + "_p95"] - d[col + "_mean"]], color="black",
                    ls=LINES[i], marker=MARKERS[i], mfc=["black", "white", "0.6"][i], mec="black", ms=3.2, lw=0.8, elinewidth=0.5, capsize=1.2, label=lab)
axs[0].axhline(0.95, color="black", lw=0.6, ls="--")
wt = os.path.join(res, "weighted.csv")
if os.path.exists(wt):
    w = pd.read_csv(wt); w = w[w.model == "pointnet"].groupby("target").coverage_upper.mean()
    for i, t in enumerate(tg):
        if t in w: axs[0].plot(-3.5, w[t], MARKERS[i], mfc="0.85", mec="black", mew=0.5, ms=4, zorder=5)
    axs[0].plot([], [], "s", mfc="0.85", mec="black", mew=0.5, ms=4, label=r"Weighted, $N=0$ (offset left)")
    axs[0].legend(fontsize=6, loc="lower right")
for ax in axs: ax.set_xlabel(r"Target-domain FE runs per load case, $N$"); ax.set_xticks([0, 20, 40, 80]); ax.set_xlim(-8, 85)
axs[0].set_ylabel(r"Coverage $P(y\leq\gamma_{AI}\hat y)$"); axs[1].set_ylabel("Certified automation rate")
axs[0].set_title("(a)", loc="left"); axs[1].set_title("(b)", loc="left"); axs[1].legend(fontsize=6, loc="center right")
fig.tight_layout(); save(fig, "figs/Figure_shift_%s" % tag)
print("figs ok")
