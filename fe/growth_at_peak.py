"""stress at the h/4 far-field peak on the three meshes: largest far-field nodal stress within 1 mm of the h/4 peak (dataset and h/2 mesh)
usage: growth_at_peak.py <folder with at_*_L0/L1.json> <folder with peak_*_L2.json> <out.csv>"""
import json, sys, glob, os, csv
A, P, O = sys.argv[1:4]; rows = []
for f in sorted(glob.glob(os.path.join(A, "at_*_L1.json"))):
    d = os.path.basename(f)[3:-8]; p = json.load(open(os.path.join(P, "peak_%s_L2.json" % d))); R = {}
    for t in ("L0", "L1"):
        J = json.load(open(os.path.join(A, "at_%s_%s.json" % (d, t))))
        for l in ("VER", "HOR", "DIA", "TOR"):
            v = [J[k] for k in J if l in k.upper()][0]
            R[l, t] = (max(z[1] for z in v["near"] if z[0] < 1.0 and z[5]), max([z[1] for z in v["near"] if z[0] < 0.5 and z[5]] or [0]), v["shift"], v["vm_max_far"])
    for l in ("VER", "HOR", "DIA", "TOR"):
        rows.append(dict(design=d, lc=l, at_L0=R[l, "L0"][0], at_L1=R[l, "L1"][0], at_L2=p[l]["vm_max_far"], at_L1_r05=R[l, "L1"][1], shift_L0=R[l, "L0"][2], shift_L1=R[l, "L1"][2], chk_L1=R[l, "L1"][3]))
w = csv.DictWriter(open(O, "w", newline=""), fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows); print(len(rows), "rows")
