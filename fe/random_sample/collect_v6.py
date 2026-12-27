"""Collect the v6 refinement results: python3 collect_v6.py <article_5 folder>. Writes notes/v6_table.csv, growth_v6.csv, kink_v6.json"""
import csv, glob, json, os, sys
import numpy as np
A = sys.argv[1]; W = os.path.join(A, "fe_runs", "deepjeb_v6"); S = os.path.join(A, "scripts", "v6"); sys.path.insert(0, S)
LC = ("VER", "HOR", "DIA", "TOR"); samp = json.load(open(os.path.join(S, "sample20.json")))["designs"]
lab = {(r["id"], r["lc"].upper()): r for r in csv.DictReader(open(os.path.join(A, "data", "field_peaks.csv")))}
J = lambda f: json.load(open(os.path.join(W, f))); T, G, K = [], [], []
kf = os.path.join(A, "notes", "kink_v6.json"); K = json.load(open(kf)) if os.path.exists(kf) else []; have = {k["design"] for k in K}
for d in ["10_30"] + samp:
    if not all(os.path.exists(os.path.join(W, f % d)) for f in ("at_%s_L1.json", "at_%s_L0.json", "peak_%s_L2.json")): continue
    p = [J("peak_%s_L%d.json" % (d, k)) for k in range(3)]; at = [J("at_%s_L%d.json" % (d, k)) for k in range(2)]
    for l in LC:
        q = lab[d, l]; pk = lambda D: D[[k for k in D if l in k.upper()][0]]
        r = dict(design=d, lc=l, sample=int(d in samp), label_raw=float(q["peak_all"]), label_far=float(q["peak_far6"]))
        for k in range(2): r["raw_L%d" % k] = pk(p[k])["vm_max_all"]
        for k in range(3): r["far_L%d" % k] = pk(p[k])["vm_max_far"]
        r["in_refined"] = pk(p[2])["peak_in_refined"]; r["on_interface"] = pk(p[2])["peak_on_interface"]; T.append(r)
        g = [max([z[1] for z in pk(a)["near"] if z[0] < 1.0 and z[5]] or [float("nan")]) for a in at]
        G.append(dict(design=d, lc=l, at_L0=g[0], at_L1=g[1], at_L2=r["far_L2"], shift_L1=pk(at[1])["shift"]))
    if d not in have:
        import crease_kink as C
        s = C.surface(os.path.join(A, "data", "deepjeb", "decks", "SolverDeck", d + ".fem"))
        for l in LC:
            x = np.array(p[2][l]["peak_xyz"]); e = {"kink%.1f" % t: C.kink(s, x, t)[0] for t in (0.2, 0.4, 0.6)}; e.update(design=d, lc=l, surf=C.kink(s, x, 0.6)[1]); K.append(e)
        json.dump(K, open(kf, "w"), indent=1)
for f, R in (("v6_table.csv", T), ("growth_v6.csv", G)):
    w = csv.DictWriter(open(os.path.join(A, "notes", f), "w", newline=""), fieldnames=list(R[0])); w.writeheader(); w.writerows(R)
print(len(T) // 4, "designs collected")
