import pandas as pd, numpy as np, matplotlib.pyplot as plt
from figstyle import *
g = pd.read_csv("gci_table.csv")
LCS = ["VER", "HOR", "DIA", "TOR"]; NAME = {"VER": "Vertical", "HOR": "Horizontal", "DIA": "Diagonal", "TOR": "Torsion"}
fig, ax = plt.subplots(figsize=(W1, W1 * 0.78))
rng = np.random.default_rng(0)
for i, L in enumerate(LCS):
    d = g[g.lc == L]; j = rng.uniform(-0.12, 0.12, len(d))
    ax.plot(i - 0.17 + j, d.r_raw, "o", mfc="black", mec="black", ms=3)
    ax.plot(i + 0.17 + j, d.r_far, "s", mfc="white", mec="black", mew=0.6, ms=3)
ax.axhline(1, color="black", lw=0.6)
ax.set_yscale("log"); ax.set_yticks([1, 1.1, 1.25, 1.5, 2, 3, 4]); ax.set_yticklabels(["1", "1.1", "1.25", "1.5", "2", "3", "4"]); ax.minorticks_off()
ax.set_xticks(range(4)); ax.set_xticklabels([NAME[l] for l in LCS])
ax.set_ylabel(r"Peak ratio $\sigma_{\mathrm{vM}}(h/2)\,/\,\sigma_{\mathrm{vM}}(h)$")
ax.plot([], [], "o", mfc="black", mec="black", ms=3, label="Raw peak (all nodes)")
ax.plot([], [], "s", mfc="white", mec="black", mew=0.6, ms=3, label=r"Far-field peak ($r>6$ mm)")
ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.42), fontsize=6.3)
ax.set_xlim(-0.6, 3.6); ax.set_ylim(0.95, 4.5)
save(fig, "figs/Figure_3_label_refinement")
