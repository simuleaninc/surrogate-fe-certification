import pandas as pd, numpy as np, matplotlib.pyplot as plt
from figstyle import *
fig, axs = plt.subplots(1, 2, figsize=(W2 * 0.72, W2 * 0.38))
MK = {"ver": ("o", "black"), "hor": ("s", "white"), "dia": ("^", "0.55"), "tor": ("D", "white")}
NAME = {"ver": "Vertical", "hor": "Horizontal", "dia": "Diagonal", "tor": "Torsion"}
for ax, (tag, title, lim) in zip(axs, [("raw", "(a) Raw peak labels", (200, 3000)), ("far6", r"(b) Far-field labels ($r>6$ mm)", (80, 2000))]):
    p = pd.read_csv("%s/predictions.csv" % tag)
    p = p[(p.model == "pointnet") & (p.seed == 0) & (p.set == "test_id")]
    for lc, (m, f) in MK.items():
        d = p[p.lc == lc]
        ax.plot(d.y_true, d.y_pred, m, mfc=f, mec="black", mew=0.4, ms=2.2, label=NAME[lc])
    ax.plot(lim, lim, color="black", lw=0.6)
    for k in (1.25, 1 / 1.25): ax.plot(lim, [l * k for l in lim], color="0.5", lw=0.5, ls="--")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
    import matplotlib.ticker as mt
    tk = [t for t in [100, 200, 500, 1000, 2000] if lim[0] <= t <= lim[1]]
    for a_ in (ax.xaxis, ax.yaxis):
        a_.set_major_locator(mt.FixedLocator(tk)); a_.set_major_formatter(mt.FixedFormatter([str(t) for t in tk])); a_.set_minor_formatter(mt.NullFormatter())
    ax.set_xlabel("FE label $y$ (MPa)"); ax.set_title(title, loc="left")
    r = np.log(p.y_pred / p.y_true); ax.text(0.97, 0.04, "median |error| %.1f%%" % (100 * np.median(np.abs(np.exp(r) - 1))), transform=ax.transAxes, ha="right", fontsize=6.5)
axs[0].set_ylabel(r"Surrogate $\hat y$ (MPa)"); axs[0].legend(loc="upper left", fontsize=6, handletextpad=0.2)
fig.tight_layout(); save(fig, "figs/Figure_4_parity")
