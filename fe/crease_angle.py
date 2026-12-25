"""True concave angle at each far-field peak: angle between the outward normals of the curved (six-node) surface faces of the
dataset mesh that meet within TOL of the peak. Smooth curvature inside a face does not count.
usage: crease_kink.py <peak dir> <out.json> <deck>...   Also: mesh quality of the elements at the peak, h and h/2."""
import sys, json, os, glob, numpy as np
sys.dont_write_bytecode = True
from fem2inp import parse
from scipy.spatial import cKDTree
FACES = [(0, 1, 2), (0, 3, 1), (1, 3, 2), (2, 3, 0)]; MID = {(0, 1): 4, (1, 2): 5, (0, 2): 6, (0, 3): 7, (1, 3): 8, (2, 3): 9}
def Nf(u, v): w = 1 - u - v; return np.array([w * (2 * w - 1), u * (2 * u - 1), v * (2 * v - 1), 4 * w * u, 4 * u * v, 4 * v * w])
def dNf(u, v):
    w = 1 - u - v
    return np.array([-(4 * w - 1), 4 * u - 1, 0, 4 * (w - u), 4 * v, -4 * v]), np.array([-(4 * w - 1), 0, 4 * v - 1, -4 * u, 4 * u, 4 * (w - v)])
G = [(a / 40, b / 40) for a in range(41) for b in range(41 - a)]; NG = np.array([Nf(*g) for g in G])
DU = np.array([dNf(*g)[0] for g in G]); DV = np.array([dNf(*g)[1] for g in G])
def surface(deck):
    X, T, *_ = parse(deck); ids = np.array(sorted(X)); P = np.array([X[i] for i in ids]); pos = np.zeros(ids.max() + 1, int); pos[ids] = np.arange(len(ids)); t = pos[T]
    F = np.vstack([np.sort(t[:, list(q)], 1) for q in FACES]); E = np.tile(np.arange(len(t)), 4); K = np.repeat(np.arange(4), len(t))
    _, i, c = np.unique(F, axis=0, return_index=True, return_counts=True); i = i[c == 1]; tri, op = [], []
    for e, k in zip(E[i], K[i]):
        a, b, c_ = FACES[k]; r = t[e]; tri.append([r[a], r[b], r[c_]] + [r[MID[tuple(sorted(q))]] for q in ((a, b), (b, c_), (a, c_))]); op.append(r[[3, 2, 0, 1][k]])
    tri = np.array(tri); return P, tri, np.array(op), cKDTree(P[tri[:, :3]].mean(1))
def kink(S, x, tol):
    P, tri, op, tree = S; rows = []
    for q in tree.query_ball_point(x, 5.0):
        Y = NG @ P[tri[q]]; r = np.linalg.norm(Y - x, axis=1); m = int(r.argmin())
        if r[m] > tol: continue
        n = np.cross(DU[m] @ P[tri[q]], DV[m] @ P[tri[q]]); n /= np.linalg.norm(n); n *= -np.sign(n @ (P[op[q]] - Y[m])); rows.append((r[m], n, Y.mean(0), q))
    best = 0.0
    for a in range(len(rows)):
        for b in range(a + 1, len(rows)):
            if len(set(tri[rows[a][3]][:3]) & set(tri[rows[b][3]][:3])) < 2: continue
            if rows[a][1] @ (rows[b][2] - rows[a][2]) > 1e-9: best = max(best, float(np.degrees(np.arccos(np.clip(rows[a][1] @ rows[b][1], -1, 1)))))
    return best, min([r[0] for r in rows], default=9.0)
if __name__ == "__main__":
    out = []
    for deck in sys.argv[3:]:
        d = os.path.basename(deck)[:-4]; f = os.path.join(sys.argv[1], "peak_%s_L2.json" % d)
        if not os.path.exists(f): continue
        S = surface(deck); J = json.load(open(f))
        for l in ["VER", "HOR", "DIA", "TOR"]:
            x = np.array(J[l]["peak_xyz"]); r = {("kink%.1f" % t): kink(S, x, t)[0] for t in (0.2, 0.4, 0.6)}
            r.update(design=d, lc=l, surf=kink(S, x, 0.6)[1]); out.append(r); print(r, flush=True)
    json.dump(out, open(sys.argv[2], "w"), indent=1)
