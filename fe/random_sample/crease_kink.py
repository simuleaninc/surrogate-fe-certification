"""True concave angle at each far-field peak: angle between the outward normals of the curved (six-node) surface faces of the
dataset mesh that meet within TOL of the peak. Smooth curvature inside a face does not count.
usage: crease_kink.py <peak dir> <out.json> <deck>...   Also: mesh quality of the elements at the peak, h and h/2."""
import sys, json, os, glob, numpy as np
sys.dont_write_bytecode = True
from fem2inp_v5 import parse
from scipy.spatial import cKDTree
FACES = [(0, 1, 2), (0, 3, 1), (1, 3, 2), (2, 3, 0)]; MID = {(0, 1): 4, (1, 2): 5, (0, 2): 6, (0, 3): 7, (1, 3): 8, (2, 3): 9}
def Nf(u, v): w = 1 - u - v; return np.array([w * (2 * w - 1), u * (2 * u - 1), v * (2 * v - 1), 4 * w * u, 4 * u * v, 4 * v * w])
def dNf(u, v):
    w = 1 - u - v
    return np.array([-(4 * w - 1), 4 * u - 1, 0, 4 * (w - u), 4 * v, -4 * v]), np.array([-(4 * w - 1), 0, 4 * v - 1, -4 * u, 4 * u, 4 * (w - v)])
def surface(deck):
    X, T, *_ = parse(deck); ids = np.array(sorted(X)); P = np.array([X[i] for i in ids]); pos = np.zeros(ids.max() + 1, int); pos[ids] = np.arange(len(ids)); t = pos[T]
    F = np.vstack([np.sort(t[:, list(q)], 1) for q in FACES]); E = np.tile(np.arange(len(t)), 4); K = np.repeat(np.arange(4), len(t))
    _, i, c = np.unique(F, axis=0, return_index=True, return_counts=True); i = i[c == 1]; tri, op = [], []
    for e, k in zip(E[i], K[i]):
        a, b, c_ = FACES[k]; r = t[e]; tri.append([r[a], r[b], r[c_]] + [r[MID[tuple(sorted(q))]] for q in ((a, b), (b, c_), (a, c_))]); op.append(r[[3, 2, 0, 1][k]])
    tri = np.array(tri); return P, tri, np.array(op), cKDTree(P[tri[:, :3]].mean(1))
UV = np.array([(0, 0), (1, 0), (0, 1), (.5, 0), (.5, .5), (0, .5)], float); EDGES = ((0, 1, 3), (1, 2, 4), (2, 0, 5)); TC = np.array([1 / 3, 1 / 3])
def normal(S, f, uv):
    """outward unit normal of curved face f at uv; the outward side is taken once per face from its corner triangle"""
    P, tri, op, _ = S; u, v = dNf(*uv); Q = P[tri[f]]; w = np.cross(u @ Q, v @ Q); c = Q[:3]; nf = np.cross(c[1] - c[0], c[2] - c[0])
    return -w / np.linalg.norm(w) * np.sign(nf @ (P[op[f]] - c.mean(0)))
def kink(S, x, tol):
    """largest concave angle between two faces along their shared edges within tol of x, and the distance of the nearest edge point.
    The sign is local: a small step from the edge into each face has to rise above the tangent plane of the other face."""
    P, tri, op, tree = S; E = {}; best, near = 0.0, 9.0
    for f in tree.query_ball_point(x, 5.0):
        for p, q, m in EDGES: E.setdefault(tri[f, m], []).append((f, p, q))
    for L in E.values():
        if len(L) != 2: continue
        (f, p, q), (g, _, _) = L; lp, lq = list(tri[g]).index(tri[f][p]), list(tri[g]).index(tri[f][q])
        for t in np.linspace(0, 1, 41):
            a = UV[p] * (1 - t) + UV[q] * t; b = UV[lp] * (1 - t) + UV[lq] * t; y = Nf(*a) @ P[tri[f]]; r = np.linalg.norm(y - x); near = min(near, r)
            if r > tol: continue
            nf, ng = normal(S, f, a), normal(S, g, b)
            up = (Nf(*(b + .02 * (TC - b))) @ P[tri[g]] - y) @ nf > 0 and (Nf(*(a + .02 * (TC - a))) @ P[tri[f]] - y) @ ng > 0
            if up: best = max(best, float(np.degrees(np.arccos(np.clip(nf @ ng, -1, 1)))))
    return best, near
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
