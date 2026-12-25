"""v4 data plots, one PNG per panel (house style of article_writing_rules_v2, Sec. 10.4).
Times New Roman, ticks and axis titles 8 pt, legend 7 pt in a white box with a thin black border inside the frame,
closed frame with inward major and minor ticks on four sides, no grid, no titles, grayscale. PNG at 1000 dpi."""
import os, sys, json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.ticker as mt
A5 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "analysis"); OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "panels"); os.makedirs(OUT, exist_ok=True)
MM = 1 / 25.4
import matplotlib._mathtext as _mm; _mm.SHRINK_FACTOR = 0.78   # subscripts of 8 pt text at 6.2 pt
plt.rcParams.update({
    "font.family": "Times New Roman", "mathtext.fontset": "custom", "mathtext.rm": "Times New Roman",
    "mathtext.it": "Times New Roman:italic", "mathtext.bf": "Times New Roman:bold",
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.45,
    "ytick.minor.width": 0.45, "xtick.major.size": 3.2, "ytick.major.size": 3.2, "xtick.minor.size": 1.8, "ytick.minor.size": 1.8,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.minor.visible": True, "ytick.minor.visible": True, "axes.grid": False, "lines.linewidth": 1.0,
    "legend.frameon": True, "legend.fancybox": False, "legend.edgecolor": "black", "legend.framealpha": 1.0,
    "legend.borderpad": 0.4, "axes.unicode_minus": True, "axes.formatter.use_mathtext": False,
    "savefig.dpi": 1000, "pdf.fonttype": 42})
def leg(ax, **k):
    L = ax.legend(**k); L.get_frame().set_linewidth(0.5); return L
def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=1000)   # fixed canvas, no tight bbox: printed size is exact
    from PIL import Image; q = os.path.join(OUT, name + ".png"); Image.open(q).convert("RGB").save(q, dpi=(1000, 1000)); plt.close(fig)
def frame(ax):
    ax.tick_params(which="both", direction="in", top=True, right=True)
MINUS = lambda s: s.replace("-", "\u2212")
LCN = {"ver": "Vertical", "hor": "Horizontal", "dia": "Diagonal", "tor": "Torsion"}

# ---------------- NACA validation (single panel, 85 mm) ----------------
c = json.load(open(os.path.join(A5, "naca_tn2566_results.json"))); f = json.load(open(os.path.join(A5, "naca_tn2566_fine.json")))
frocht = {"N2": 2.02, "N4": 4.02, "N6": 6.00, "F4": 3.49, "F6": 5.00}
fig = plt.figure(figsize=(90 * MM, 84 * MM)); ax = fig.add_axes([0.15, 0.12, 0.81, 0.85])
lim = [1.0, 7.2]
ax.fill_between(lim, [l * 0.95 for l in lim], [l * 1.05 for l in lim], color="0.88", lw=0, label=r"$\pm$5% of measured")
ax.plot(lim, lim, color="black", lw=0.6)
lab_off = {"N2": (6, -12), "F2": (-15, 2), "N4": (-16, 3), "F4": (-16, 1), "N6": (-17, 0), "F6": (-16, 1)}
for k in ["N2", "N4", "N6", "F2", "F4", "F6"]:
    Kexp = f[k]["K_exp"]; lv = [l["K_FE"] for l in c[k]["levels"]] + [l["K_FE"] for l in f[k]["levels"][1:]]
    mk = "o" if k[0] == "N" else "s"
    ax.plot(Kexp, lv[-1], mk, mfc="black", mec="black", ms=4)
    if k in frocht: ax.plot(Kexp, frocht[k], mk, mfc="white", mec="black", mew=0.6, ms=4)
    ax.annotate(k, (Kexp, lv[-1]), xytext=lab_off[k], textcoords="offset points", fontsize=7)
ax.plot([], [], "o", mfc="black", mec="black", ms=4, ls="none", label="FE, notches")
ax.plot([], [], "s", mfc="black", mec="black", ms=4, ls="none", label="FE, fillets")
ax.plot([], [], "o", mfc="white", mec="black", mew=0.6, ms=4, ls="none", label="Photoelastic, notches")
ax.plot([], [], "s", mfc="white", mec="black", mew=0.6, ms=4, ls="none", label="Photoelastic, fillets")
ax.set_xlim(lim); ax.set_ylim(lim)
ax.xaxis.set_major_locator(mt.MultipleLocator(1)); ax.yaxis.set_major_locator(mt.MultipleLocator(1))
ax.xaxis.set_minor_locator(mt.MultipleLocator(0.5)); ax.yaxis.set_minor_locator(mt.MultipleLocator(0.5))
ax.set_xlabel(r"Measured stress concentration factor, $K_{\mathrm{t}}$"); ax.set_ylabel(r"Stress concentration factor, $K_{\mathrm{t}}$")
leg(ax, loc="lower right", handletextpad=0.4, borderaxespad=0.6)
save(fig, "naca")

# ---------------- label refinement (two panels, 88 and 80 mm) ----------------
t = pd.read_csv(os.path.join(A5, "refinement", "refinement_table.csv")); LCS = ["VER", "HOR", "DIA", "TOR"]
SA = [("x", "black", 0.8, 3.4, "Raw label, $h$/2"), ("v", "white", 0.6, 3.6, "Far-field label, $h$/2"), ("v", "0.55", 0.6, 3.6, "Far-field label, local $h$/4")]
fig = plt.figure(figsize=(88 * MM, 66 * MM)); ax = fig.add_axes([0.13, 0.14, 0.85, 0.83]); rng = np.random.default_rng(0)
for i, L in enumerate(LCS):
    d = t[t.lc == L]
    for q, (dx, y) in enumerate([(-0.25, d.raw_L1 / d.raw_L0), (0, d.far_L1 / d.far_L0), (0.25, d.far_L2 / d.far_L0)]):
        mk, fc, ew, ms, _ = SA[q]; ax.plot(i + dx + rng.uniform(-0.075, 0.075, len(d)), y, mk, mfc=fc, mec="black", mew=ew, ms=ms, ls="none")
for mk, fc, ew, ms, lab in SA: ax.plot([], [], mk, mfc=fc, mec="black", mew=ew, ms=ms, ls="none", label=lab)
ax.axhline(1, color="black", lw=0.5, ls="--")
ax.set_yscale("log"); ax.yaxis.set_major_locator(mt.FixedLocator([1, 1.5, 2, 3, 4, 6]))
ax.yaxis.set_major_formatter(mt.FixedFormatter(["1", "1.5", "2", "3", "4", "6"]))
ax.yaxis.set_minor_locator(mt.FixedLocator([1.1, 1.2, 1.3, 1.4, 2.5, 3.5, 5])); ax.yaxis.set_minor_formatter(mt.NullFormatter())
ax.set_xticks(range(4)); ax.set_xticklabels([LCN[l.lower()[:3]] for l in LCS]); ax.xaxis.set_minor_locator(mt.NullLocator())
ax.set_xlabel("Load case"); ax.set_ylabel("Ratio to the peak on the dataset mesh")
ax.set_xlim(-0.55, 3.55); ax.set_ylim(0.95, 6.6); leg(ax, loc="upper right", borderaxespad=0.5, handletextpad=0.3, labelspacing=0.3)
save(fig, "refinement")
k = pd.DataFrame(json.load(open(os.path.join(A5, "refinement", "crease_angle.json")))); m = t.merge(k, on=["design", "lc"])
gf = os.path.join(A5, "refinement", "growth_at_peak.csv")
if os.path.exists(gf): m = m.merge(pd.read_csv(gf), on=["design", "lc"]); m["g"] = 100 * (m.at_L2 / m.at_L1 - 1)
else: m["g"] = 100 * (m.far_L2 / m.far_L1 - 1); print("WARNING growth peak to peak")
MK = {"ver": ("o", "black"), "hor": ("s", "white"), "dia": ("^", "0.55"), "tor": ("D", "white")}
fig = plt.figure(figsize=(80 * MM, 66 * MM)); ax = fig.add_axes([0.15, 0.14, 0.82, 0.83])
from scipy.optimize import brentq
def growth(turn):
    w = np.radians(180 + turn); return 100 * (2 ** (1 - brentq(lambda l: np.sin(l * w) + l * np.sin(w), 0.4, 0.99999)) - 1)
xx = np.linspace(1, 100, 100); ax.axvline(10, color="0.45", lw=0.6, ls=(0, (1, 1.5)))
for L in ["TOR", "DIA", "HOR", "VER"]:
    d = m[m.lc == L]; mk, fc = MK[L.lower()]; ax.plot(d["kink0.4"], d.g, mk, mfc=fc, mec="black", mew=0.5, ms=2.9, ls="none", zorder=3)
for L in LCS: mk, fc = MK[L.lower()]; ax.plot([], [], mk, mfc=fc, mec="black", mew=0.5, ms=2.9, ls="none", label=LCN[L.lower()])
ax.plot(np.r_[0, xx], np.r_[0, [growth(x) for x in xx]], "--", color="black", lw=0.8, dashes=(6, 2), label="Re-entrant corner, theory")
ax.set_xlabel("Concave angle at the $h$/4 peak (°)"); ax.set_ylabel(r"Stress increase from $h$/2 to $h$/4 (%)")
ax.set_xlim(-3, 100); ax.xaxis.set_major_locator(mt.MultipleLocator(20)); ax.xaxis.set_minor_locator(mt.MultipleLocator(10))
hi = 10 * np.ceil(m.g.max() / 10) + 5; ax.set_ylim(-3, max(45, hi)); ax.yaxis.set_major_locator(mt.MultipleLocator(10)); ax.yaxis.set_minor_locator(mt.MultipleLocator(5))
leg(ax, loc="lower right", bbox_to_anchor=(1, 0.07), borderaxespad=0.5, handletextpad=0.4, labelspacing=0.3); save(fig, "crease_growth")

# ---------------- parity (two panels, 65 mm each) ----------------
for tag, lim in [("raw", (200, 3000)), ("far6", (80, 2000))]:
    p = pd.read_csv(os.path.join(A5, tag, "predictions.csv")); p = p[(p.model == "pointnet") & (p.seed == 0) & (p.set == "test_id")]
    fig = plt.figure(figsize=(69 * MM, 63 * MM)); ax = fig.add_axes([0.18, 0.149, 0.76, 0.8324])
    for lc in ["tor", "dia", "hor", "ver"]:
        m, fc = MK[lc]; d = p[p.lc == lc]; ax.plot(d.y_true, d.y_pred, m, mfc=fc, mec="black", mew=0.35, ms=2.0, ls="none")
    for lc, (m, fc) in MK.items(): ax.plot([], [], m, mfc=fc, mec="black", mew=0.4, ms=2.6, ls="none", label=LCN[lc])
    ax.plot(lim, lim, color="black", lw=0.6)
    for k in (1.25, 0.75): ax.plot(lim, [l * k for l in lim], color="0.45", lw=0.6, ls=(0, (3, 2)))
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
    tk = [t for t in [100, 200, 500, 1000, 2000] if lim[0] <= t <= lim[1]]
    for a_ in (ax.xaxis, ax.yaxis):
        a_.set_major_locator(mt.FixedLocator(tk)); a_.set_major_formatter(mt.FixedFormatter([str(t) for t in tk])); a_.set_minor_formatter(mt.NullFormatter())
    ax.set_xlabel(r"FE label, $y$ (MPa)"); ax.set_ylabel(r"Surrogate prediction, $\hat{y}$ (MPa)")
    leg(ax, loc="upper left", handletextpad=0.2, borderaxespad=0.5, markerscale=1.3)
    save(fig, "parity_%s" % tag)

# ---------------- exchangeable: automation and P(pass|fail) vs alpha (2 x 2, 85 mm each) ----------------
ex = pd.read_csv(os.path.join(A5, "far6", "results", "exchangeable_summary.csv"))
SCH = [("cp", "marginal", "Factor, marginal", "-", "o", "white"), ("cp", "lc", "Factor, load case", (0, (7, 2)), "s", "black"),
       ("cp", "lc_kt", r"Factor, load case $\times$ $K_{\mathrm{t}}$", (0, (3, 1.5)), "^", "0.8"),
       ("crc", "lc", "Risk control, load case", (0, (1, 1.5)), "D", "0.55"), ("lab", "lc", "Label-conditional, load case", (0, (5, 1.5, 1, 1.5)), "v", "white")]
for model in ["pointnet", "gboost"]:
    for col, yl, nm in [("automation", "Certified share of checks", "auto"), ("false_safe_given_fail", r"Failing checks passed, $P(d=\mathrm{pass}\mid y>S)$", "fpass")]:
        fig = plt.figure(figsize=(84 * MM, 60 * MM)); ax = fig.add_axes([0.15, 0.155, 0.82, 0.82])
        for kk, (rule, sch, lab, ls, mk, mf) in enumerate(SCH):
            dg = [0.92, 0.96, 1.0, 1.04, 1.08][kk]
            d = ex[(ex.model == model) & (ex.rule == rule) & (ex.scheme == sch) & (ex.allow == 350)].sort_values("alpha")
            m = d[col + "_mean"].values; lo = np.clip(m - d[col + "_p05"].values, 0, None); hi = np.clip(d[col + "_p95"].values - m, 0, None)
            if col == "false_safe_given_fail":
                keep = m >= 1e-3; ax.errorbar(d.alpha[keep] * dg, m[keep], yerr=[np.minimum(lo[keep], m[keep] * 0.999), hi[keep]], ls=ls, marker=mk, mfc=mf, mec="black", color="black", ms=2.8, lw=0.7, elinewidth=0.45, capsize=1.2, label=lab)
            else:
                ax.errorbar(d.alpha * dg, m, yerr=[lo, hi], ls=ls, marker=mk, mfc=mf, mec="black", color="black", ms=2.8, lw=0.7, elinewidth=0.45, capsize=1.2, label=lab)
        ax.set_xscale("log"); ax.set_xlim(0.0082, 0.122)
        ax.xaxis.set_major_locator(mt.FixedLocator([0.01, 0.02, 0.05, 0.1])); ax.xaxis.set_major_formatter(mt.FixedFormatter(["0.01", "0.02", "0.05", "0.10"]))
        ax.xaxis.set_minor_formatter(mt.NullFormatter())
        ax.set_xlabel(r"Risk level, $\alpha$"); ax.set_ylabel(yl)
        if col == "automation":
            ax.set_ylim(-0.03, 1.03); ax.yaxis.set_major_locator(mt.FixedLocator([0, 0.2, 0.4, 0.6, 0.8, 1.0])); ax.yaxis.set_minor_locator(mt.MultipleLocator(0.1))
        else:
            ax.plot([0.008, 0.125], [0.008, 0.125], color="0.55", lw=0.9, label=r"$P=\alpha$")
            ax.set_yscale("log"); ax.set_ylim(1e-3, 1)
            ax.yaxis.set_major_locator(mt.FixedLocator([0.001, 0.01, 0.1, 1])); ax.yaxis.set_major_formatter(mt.FixedFormatter(["0.001", "0.01", "0.1", "1"]))
            ax.yaxis.set_minor_formatter(mt.NullFormatter())
            if model == "pointnet":
                h, l = ax.get_legend_handles_labels(); o = [l.index(z[2]) for z in SCH] + [l.index(r"$P=\alpha$")]
                fl = plt.figure(figsize=(168 * MM, 11 * MM)); L = fl.legend([h[z] for z in o], [l[z] for z in o], loc="center", ncol=3, handlelength=3.2, columnspacing=2.2, labelspacing=0.35, borderpad=0.4); L.get_frame().set_linewidth(0.5); save(fl, "auto_legend")
        save(fig, "%s_%s" % (nm, model))

# ---------------- class coverage (single panel, 140 mm) ----------------
fig = plt.figure(figsize=(140 * MM, 62 * MM)); ax = fig.add_axes([0.09, 0.19, 0.89, 0.78])
keys = list(range(12))
for k, (rule, sch, lab, ls, mk, mf) in enumerate(SCH[:3]):
    d = ex[(ex.model == "pointnet") & (ex.rule == rule) & (ex.scheme == sch) & (ex.allow == 350) & (ex.alpha == 0.05)].iloc[0]
    x = np.arange(12) + (k - 1) * 0.24
    m = np.array([d["covcls_%d_mean" % q] for q in keys])
    ax.errorbar(x, m, yerr=[m - [d["covcls_%d_p05" % q] for q in keys], np.array([d["covcls_%d_p95" % q] for q in keys]) - m],
                fmt=mk, mfc=mf, mec="black", ecolor="black", ms=3.4, elinewidth=0.5, capsize=1.2, label={"Factor, marginal": "One marginal factor", "Factor, load case": "Factor per load case"}.get(lab, r"Factor per load case and $K_{\mathrm{t}}$ class"))
ax.axhline(0.95, color="black", lw=0.6, ls=(0, (4, 2)), label="Nominal level")
ax.set_xticks(range(12)); ax.set_xticklabels([["low", "mid", "high"][q % 3] for q in keys])
for q, nm in enumerate(["Vertical", "Horizontal", "Diagonal", "Torsion"]): ax.text(3 * q + 1, -0.105, nm, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8)
for q in (2.5, 5.5, 8.5): ax.axvline(q, color="0.45", lw=0.5, ls=(0, (1, 1.5)))
ax.xaxis.set_minor_locator(mt.NullLocator()); ax.set_xlim(-0.6, 11.6); ax.set_ylim(0.76, 1.01)
ax.yaxis.set_major_locator(mt.MultipleLocator(0.05)); ax.yaxis.set_minor_locator(mt.MultipleLocator(0.01))
ax.set_ylabel(r"Coverage, $P(y\leq\gamma_{\mathrm{AI}}\,\hat{y}\mid c)$"); ax.set_xlabel(r"Class, $c$ ($K_{\mathrm{t}}$ tertile and load case)", labelpad=14)
leg(ax, loc="lower left", borderaxespad=0.5, ncol=2, handletextpad=0.3, columnspacing=1.2)
save(fig, "classcov")

# ---------------- shift (two panels, 84 mm each) ----------------
sh = pd.read_csv(os.path.join(A5, "raw", "results", "shift_summary.csv"))
wt = pd.read_csv(os.path.join(A5, "raw", "results", "weighted.csv")); wt = wt[wt.model == "pointnet"].groupby("target").mean(numeric_only=True)
TG = [("ood_latent", "DeepJEB latent-space OOD"), ("ood_performance", "DeepJEB performance-based OOD"), ("simjeb", "SimJEB")]
ST = [("-", "o", "black"), ((0, (6, 2)), "s", "white"), ((0, (1, 1.5)), "^", "0.55")]; WX = -16
for col, yl, nm in [("coverage_upper", r"Coverage, $P(y\leq\gamma_{\mathrm{AI}}\,\hat{y})$", "shift_cov"), ("automation", "Certified share of checks", "shift_auto")]:
    fig = plt.figure(figsize=(84 * MM, 62 * MM)); ax = fig.add_axes([0.15, 0.15, 0.82, 0.82])
    ax.axvspan(2.2, 18.2, color="0.90", lw=0); ax.axvline(-6.5, color="0.45", lw=0.5, ls=(0, (1, 1.5)))
    for q, ((t, lab), (ls, mk, mf)) in enumerate(zip(TG, ST)):
        dx = (q - 1) * 0.95
        d = sh[(sh.model == "pointnet") & (sh.rule == "cp") & (sh.scheme == "lc") & (sh.target == t)].sort_values("N"); d = d[d.N != 10]
        for part, l_ in [(d[d.N == 0], "none"), (d[d.N > 0], ls)]:
            m = part[col + "_mean"].values
            ax.errorbar(part.N + dx, m, yerr=[np.clip(m - part[col + "_p05"].values, 0, None), np.clip(part[col + "_p95"].values - m, 0, None)], color="black", ls=l_,
                        marker=mk, mfc=mf, mec="black", ms=3.2, lw=0.7, elinewidth=0.45, capsize=1.3, label=lab if l_ != "none" else None)
        if t in wt.index and col in wt.columns: ax.plot(WX + dx, wt.loc[t, col], mk, mfc=mf, mec="black", mew=0.6, ms=3.2)
    ax.set_xlim(-24, 86); ax.xaxis.set_major_locator(mt.FixedLocator([WX, 0, 20, 40, 60, 80])); ax.xaxis.set_major_formatter(mt.FixedFormatter(["weighted", "0", "20", "40", "60", "80"])); ax.xaxis.set_minor_locator(mt.FixedLocator([10, 30, 50, 70]))
    ax.set_xlabel(r"Target designs for recalibration, $N$"); ax.set_ylabel(yl)
    if col == "coverage_upper":
        ax.axhline(0.95, color="black", lw=0.6, ls=(0, (4, 2)), label="Nominal level")
        ax.set_ylim(0.55, 1.02); ax.yaxis.set_major_locator(mt.MultipleLocator(0.1)); ax.yaxis.set_minor_locator(mt.MultipleLocator(0.05))
        leg(ax, loc="lower right", borderaxespad=0.5, handlelength=3, labelspacing=0.3); ax.text(10, 0.82, "all checks deferred", rotation=90, ha="center", va="center", fontsize=7.5)
    else:
        ax.set_ylim(-0.02, 1.02); ax.yaxis.set_major_locator(mt.MultipleLocator(0.2)); ax.yaxis.set_minor_locator(mt.MultipleLocator(0.1)); ax.text(10, 0.42, "all checks deferred", rotation=90, ha="center", va="center", fontsize=7.5)
    save(fig, nm)
print("panels:", sorted(os.listdir(OUT)))
