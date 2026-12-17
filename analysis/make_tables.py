import pandas as pd, numpy as np, json
out = []
# Table 1: NACA
n = pd.read_csv("figs/naca_table.csv")
c = json.load(open("naca_tn2566_results.json"))
out.append("TABCAP: Table 1. Elastic stress concentration factors of the NACA TN-2566 panels [Hardrath1951]: measured (strain gauges), photoelastic (Frocht, as reported in [Hardrath1951]) and present FE (finest of five arc-seeding levels). Spread: range of the three finest levels relative to the finest value.")
out.append("| Panel | Radius (in) | K_{t}, measured | K_{t}, photoelastic | K_{t}, FE | FE vs measured (%) | Spread (%) |")
out.append("|---|---|---|---|---|---|---|")
fro = {"N2": "2.02", "N4": "4.02", "N6": "6.00", "F2": "–", "F4": "3.49", "F6": "5.00"}
for _, r in n.iterrows():
    out.append("| %s | %.3f | %.2f | %s | %.3f | %+.1f | %.2f |" % (r.specimen, c[r.specimen]["R_in"], r.K_meas, fro[r.specimen], r.K_FE_finest, r.dev_pct, r.spread_last3_pct))
out.append("")
# Table 2: label verification
g = pd.read_csv("gci_table.csv")
out.append("TABCAP: Table 2. Verification of the DeepJEB labels on 11 designs (44 load cases): Abaqus re-solve on the dataset mesh vs dataset values, and peak ratio under uniform h/2 refinement.")
out.append("| Load case | Re-solve vs dataset, raw (max abs %) | Re-solve vs field, far-field (max abs %) | h/2 ratio, raw (min–max) | h/2 ratio, far-field (median; max) |")
out.append("|---|---|---|---|---|")
for L, nm in [("VER", "Vertical"), ("HOR", "Horizontal"), ("DIA", "Diagonal"), ("TOR", "Torsion")]:
    d = g[g.lc == L]
    out.append("| %s | %.2f | %.2f | %.2f–%.2f | %.3f; %.3f |" % (nm, 100 * d.dev_raw_label.abs().max(), 100 * d.dev_far_label.abs().max(), d.r_raw.min(), d.r_raw.max(), d.r_far.median(), d.r_far.max()))
out.append("")
# Table 3: accuracy
out.append("TABCAP: Table 3. Surrogate accuracy on the test-ID designs (mean of three seeds): mean absolute relative error (MARE) and coefficient of determination of log stress (R^{2}_{log}).")
out.append("| Labels | Model | Vertical MARE / R^{2}_{log} | Horizontal | Diagonal | Torsion |")
out.append("|---|---|---|---|---|---|")
for tag, nm in [("raw", "Raw"), ("far6", "Far-field")]:
    a = pd.read_csv("%s/results/accuracy.csv" % tag); a = a[a.set == "test_id"].groupby(["model", "lc"])[["mape", "r2_log"]].mean()
    for m, mn in [("pointnet", "Point-cloud network"), ("gboost", "Gradient boosting")]:
        out.append("| %s | %s | " % (nm, mn) + " | ".join("%.1f%% / %.2f" % (100 * a.loc[(m, l), "mape"], a.loc[(m, l), "r2_log"]) for l in ["ver", "hor", "dia", "tor"]) + " |")
out.append("")
# Table 4: gamma
gm = pd.read_csv("far6/results/gamma.csv"); gm = gm[gm.model == "pointnet"]
out.append("TABCAP: Table 4. Surrogate safety factor γ_{AI} of the point-cloud network on far-field labels (mean over three seeds; calibration on the 496 exchangeable designs). K_{t} classes are tertiles of the curvature proxy k_{99}.")
out.append("| α | Class | Vertical | Horizontal | Diagonal | Torsion |")
out.append("|---|---|---|---|---|---|")
for a in [0.01, 0.05, 0.10]:
    for k, kn in [(-1, "load case"), (0, "low K_{t}"), (1, "mid K_{t}"), (2, "high K_{t}")]:
        d = gm[(gm.alpha == a) & (gm.ktc == k)].groupby("lc").gamma.mean()
        out.append("| %.2f | %s | " % (a, kn) + " | ".join("%.2f" % d[l] if np.isfinite(d[l]) else "∞" for l in ["ver", "hor", "dia", "tor"]) + " |")
open("ms/tables.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
