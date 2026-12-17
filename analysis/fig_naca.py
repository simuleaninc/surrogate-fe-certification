import json, numpy as np, matplotlib.pyplot as plt
from figstyle import *
c = json.load(open("naca_tn2566_results.json")); f = json.load(open("naca_tn2566_fine.json"))
frocht = {"N2": 2.02, "N4": 4.02, "N6": 6.00, "F4": 3.49, "F6": 5.00}
off = {"N2": (0.15, -0.30), "F2": (-0.15, 0.22), "N4": (0.15, -0.28), "F4": (-0.6, 0.12), "N6": (-0.62, 0.05), "F6": (0.15, -0.25)}
fig, ax = plt.subplots(figsize=(W1, W1 * 0.92))
lim = [1.5, 7.2]
ax.fill_between(lim, [l * 0.95 for l in lim], [l * 1.05 for l in lim], color="0.88", lw=0)
ax.plot(lim, lim, color="black", lw=0.6)
rows = []
for k in ["N2", "N4", "N6", "F2", "F4", "F6"]:
    Kexp = f[k]["K_exp"]; lv = [l["K_FE"] for l in c[k]["levels"]] + [l["K_FE"] for l in f[k]["levels"][1:]]
    Kfe = lv[-1]; mk = "o" if k[0] == "N" else "s"
    ax.plot(Kexp, Kfe, mk, mfc="black", mec="black", ms=4)
    if k in frocht: ax.plot(Kexp, frocht[k], mk, mfc="white", mec="black", mew=0.6, ms=4)
    ax.annotate(k, (Kexp, Kfe), xytext=(Kexp + off[k][0], Kfe + off[k][1]), fontsize=7)
    rows.append((k, Kexp, Kfe, 100 * (Kfe / Kexp - 1), 100 * (max(lv[-3:]) - min(lv[-3:])) / Kfe))
ax.plot([], [], "o", mfc="black", mec="black", label="Present FE, notched (N)")
ax.plot([], [], "s", mfc="black", mec="black", label="Present FE, filleted (F)")
ax.plot([], [], "o", mfc="white", mec="black", mew=0.6, label="Photoelastic [Frocht, cited in TN-2566]")
ax.fill_between([], [], [], color="0.88", label=r"$\pm5\%$ of measured")
ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
ax.set_xlabel(r"Measured elastic $K_t$ (strain gauges, NACA TN-2566)")
ax.set_ylabel(r"$K_t$ (FE or photoelastic)")
ax.legend(loc="upper left", handletextpad=0.4, borderaxespad=0.5, fontsize=6.3)
save(fig, "figs/Figure_2_naca_validation")
import csv
with open("figs/naca_table.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["specimen", "K_meas", "K_FE_finest", "dev_pct", "spread_last3_pct"]); w.writerows(rows)
for r in rows: print("%s meas %.2f FE %.3f dev %+.1f%% spread %.2f%%" % r)
