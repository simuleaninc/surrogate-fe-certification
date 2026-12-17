# Stream DeepJEB Field.tar.gz (nodal coordinates + signed von Mises, 4 load cases) and compute per design:
# peak |svm| over all nodes and over nodes farther than r = 3, 6, 10 mm from the coupled interface nodes.
import os
A5_ROOT = os.environ.get("A5_ROOT", os.getcwd())  # repository root; run scripts from there or set A5_ROOT
import os, sys, io, re, tarfile, urllib.request, time, numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.spatial import cKDTree
A5 = os.path.join(A5_ROOT)
DECKS = os.path.join(A5, "data", "deepjeb", "decks", "SolverDeck")
OUT = os.path.join(A5, "data", "field_peaks.csv")
URL = "https://huggingface.co/datasets/KAIST-SmartDesignLab/DeepJEB/resolve/main/Field.tar.gz"
LC = ["ver", "hor", "dia", "tor"]; RADII = [3.0, 6.0, 10.0]

def coupled_points():
    sys.path.insert(0, os.path.join(A5, "fe")); import fem2inp
    pts = []
    for f in sorted(os.listdir(DECKS))[:-1]:          # last file may be truncated
        try:
            X, T, R2, R3, F, M, SPC, mat = fem2inp.parse(os.path.join(DECKS, f))
            ns = set(); [ns.update(n) for _, n in R2]; [ns.update(n) for _, n in R3]
            pts.append(np.array([X[n] for n in ns]))
        except Exception as e:
            print("deck fail", f, e, flush=True)
    P = np.vstack(pts)
    P = np.unique(np.round(P, 2), axis=0)
    np.save(os.path.join(A5, "data", "interface_points.npy"), P)
    print("interface points", P.shape, "from", len(pts), "decks", flush=True)
    return P

TREE = None
def init(P):
    global TREE; TREE = cKDTree(P)

def work(args):
    key, raw = args
    try:
        df = pd.read_csv(io.BytesIO(raw), usecols=["coord_x(mm)", "coord_y(mm)", "coord_z(mm)"] + ["%s_stress(MPa)" % l for l in LC])
        xyz = df[["coord_x(mm)", "coord_y(mm)", "coord_z(mm)"]].values
        d, _ = TREE.query(xyz, k=1)
        rows = []
        for l in LC:
            s = np.abs(df["%s_stress(MPa)" % l].values)
            r = [key, l, float(s.max())] + [float(s[d > rr].max()) if np.any(d > rr) else float("nan") for rr in RADII]
            r.append(float(d[np.argmax(s)]))                 # distance of the raw peak to the interface set
            rows.append(r)
        return rows
    except Exception as e:
        return [[key, "ERR", str(e)]]

def stream():
    req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
    r = urllib.request.urlopen(req, timeout=120)
    tf = tarfile.open(fileobj=r, mode="r|gz")
    for m in tf:
        if m.isfile() and m.name.endswith(".csv"):
            yield os.path.splitext(os.path.basename(m.name))[0], tf.extractfile(m).read()

if __name__ == "__main__":
    P = coupled_points()
    cols = ["id", "lc", "peak_all"] + ["peak_far%d" % int(r) for r in RADII] + ["dist_raw_peak"]
    done = set(pd.read_csv(OUT, dtype={"id": str}).id) if os.path.exists(OUT) else set()
    t0 = time.time(); n = 0
    with Pool(12, initializer=init, initargs=(P,)) as pool:
        for rows in pool.imap(work, ((k, b) for k, b in stream() if k not in done), chunksize=2):
            if rows[0][1] == "ERR":
                print("ERR", rows[0], flush=True); continue
            pd.DataFrame(rows, columns=cols).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
            n += 1
            if n % 50 == 0: print("designs", n, "%.0f s" % (time.time() - t0), flush=True)
    print("ALLDONE", n, flush=True)
