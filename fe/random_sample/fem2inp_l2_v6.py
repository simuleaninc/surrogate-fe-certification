# Third mesh level (L2) for the DeepJEB label-refinement check.
# L1 is the exact h/2 refinement of the dataset mesh (fem2inp.refine). In L2, the L1 elements that descend from
# the high-stress far-field L0 elements (hot node list from hot_nodes.py, plus two layers of neighbours) are
# refined once more to h/4 with the same shape-function-preserving split. The refined zone carries its own nodes
# and is joined to the h/2 mesh by a tie constraint on the shared faces (refined side as slave).
# python fem2inp_l2.py <deck.fem> <outdir> <hot.json>
import os, sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fem2inp_v6 import parse, refine, extend_couplings

FACES = [(0, 1, 2), (0, 3, 1), (1, 3, 2), (2, 3, 0)]   # C3D10 faces S1..S4 by corner nodes


def layers(T, sel, n, block=None):
    """grow a boolean element selection by n layers of node-sharing neighbours"""
    sel = sel.copy()
    for _ in range(n):
        nodes = np.unique(T[sel, :4])
        add = np.isin(T[:, :4], nodes).any(axis=1)
        if block is not None: add &= ~block
        sel |= add
    return sel


def build(deck, outdir, hotjson, nlay=1):
    name = os.path.splitext(os.path.basename(deck))[0]
    X, T, R2, R3, F, M, SPC, mat = parse(deck)
    hot = np.array(json.load(open(hotjson))["hot"], dtype=np.int64)
    coupled = set()
    for _, nodes in R2 + R3: coupled.update(nodes)
    cpl = np.isin(T, np.array(sorted(coupled), dtype=np.int64)).any(axis=1)
    sel0 = np.isin(T, hot).any(axis=1) & ~cpl
    sel0 = layers(T, sel0, nlay, block=cpl)
    X1, T1 = refine(X, T)                       # children of L0 tet p are rows 8p..8p+7
    far_ref = coupled; R2, R3 = extend_couplings(T, T1, R2), extend_couplings(T, T1, R3)   # same held surface as on the dataset mesh
    sel1 = np.repeat(sel0, 8)
    TR, TC = T1[sel1], T1[~sel1]
    # interface faces (corner triples shared by a refined and a coarse L1 tet)
    def facekeys(TT):
        out = {}
        for e, t in enumerate(TT):
            for k, f in enumerate(FACES):
                out.setdefault(tuple(sorted(t[list(f)])), []).append((e, k))
        return out
    fr, fc = facekeys(TR), facekeys(TC)
    ikeys = set(fr) & set(fc)
    master = sorted(v for key in ikeys for v in fc[key])              # (coarse elem index, face k)
    # 6-node sets of the interface faces of each refined L1 tet (corner + mid nodes on that face)
    MID = {(0, 1): 4, (1, 2): 5, (0, 2): 6, (0, 3): 7, (1, 3): 8, (2, 3): 9}
    def face6(t, f):
        a, b, c = f
        ids = [t[a], t[b], t[c]] + [t[MID[tuple(sorted(p))]] for p in ((a, b), (b, c), (a, c))]
        return frozenset(int(v) for v in ids)
    par_if = {}
    for key in ikeys:
        for e, k in fr[key]: par_if.setdefault(e, []).append(face6(TR[e], FACES[k]))
    # duplicate the refined zone's nodes, then refine it once more
    off = 10 ** (len(str(max(X1))) + 1)
    rn = np.unique(TR); XR = {int(n) + off: X1[int(n)] for n in rn}
    X2, T2 = refine(XR, TR + off)              # children of refined L1 tet e are rows 8e..8e+7
    slave = []
    for e, f6s in par_if.items():
        f6o = [frozenset(v + off for v in s) for s in f6s]
        for c in range(8 * e, 8 * e + 8):
            t = T2[c]
            for k, f in enumerate(FACES):
                cs = set(int(v) for v in t[list(f)])
                if any(cs <= s for s in f6o): slave.append((c, k))
    iface_nodes = set()
    for c, k in slave:
        f = FACES[k]; t = T2[c]
        iface_nodes.update(int(v) for v in t[list(f)])
        iface_nodes.update(int(t[MID[tuple(sorted(p))]]) for p in ((f[0], f[1]), (f[1], f[2]), (f[0], f[2])))
    held = np.array(sorted(set(n for _, v in R2 + R3 for n in v))); assert not np.isin(TR, held).any(), "coupled node in the refined zone"
    Xall = {int(n): X1[int(n)] for n in np.unique(TC)}
    for n in np.unique(T2): Xall[int(n)] = X2[int(n)]
    for n in set(SPC) | set(r for r, _ in R2) | set(r for r, _ in R3) | set(f[1] for f in F) | set(m[1] for m in M):
        Xall.setdefault(int(n), X1[int(n)])
    print(name, "L0 tets", len(T), "hot L0 tets", int(sel0.sum()), "L1 coarse", len(TC), "L2 fine", len(T2),
          "nodes", len(Xall), "iface faces", len(ikeys), "slave faces", len(slave), flush=True)
    assert len(slave) == 4 * len(ikeys), "slave/master face count mismatch"
    write(os.path.join(outdir, "dj_%s_L2.inp" % name), Xall, TC, T2, master, slave, iface_nodes, R2, R3, F, M, SPC, mat,
          name + " L2 (h/2 with local h/4)", far_ref)
    json.dump(dict(refined_first_label=off, n_hot_L0=int(sel0.sum()), n_L2_fine=int(len(T2)), n_L1_coarse=int(len(TC)),
                   n_nodes=len(Xall), n_iface_faces=len(ikeys)), open(os.path.join(outdir, "l2_%s.json" % name), "w"), indent=1)


def write(path, X, TC, T2, master, slave, iface, R2, R3, F, M, SPC, mat, title, far_ref):
    E, nu = mat
    nC = len(TC)
    with open(path, "w") as f:
        f.write("*HEADING\n%s\n*NODE\n" % title)
        for n in sorted(X): x = X[n]; f.write("%d, %.10g, %.10g, %.10g\n" % (n, x[0], x[1], x[2]))
        f.write("*ELEMENT, TYPE=C3D10, ELSET=COARSE\n")
        for i, t in enumerate(TC, 1): f.write("%d, " % i + ", ".join(str(v) for v in t) + "\n")
        f.write("*ELEMENT, TYPE=C3D10, ELSET=FINE\n")
        for i, t in enumerate(T2, nC + 1): f.write("%d, " % i + ", ".join(str(v) for v in t) + "\n")
        f.write("*ELSET, ELSET=SOLID\nCOARSE, FINE\n")
        f.write("*SOLID SECTION, ELSET=SOLID, MATERIAL=TI64\n,\n*MATERIAL, NAME=TI64\n*ELASTIC\n%g, %g\n" % (E, nu))
        for k in range(4):
            em = [i + 1 for i, kk in master if kk == k]
            es = [nC + 1 + c for c, kk in slave if kk == k]
            if em:
                f.write("*ELSET, ELSET=MS%d\n" % (k + 1)); [f.write("%d,\n" % e) for e in em]
            if es:
                f.write("*ELSET, ELSET=SS%d\n" % (k + 1)); [f.write("%d,\n" % e) for e in es]
        f.write("*SURFACE, TYPE=ELEMENT, NAME=SMASTER\n")
        for k in range(4):
            if any(kk == k for _, kk in master): f.write("MS%d, S%d\n" % (k + 1, k + 1))
        f.write("*SURFACE, TYPE=ELEMENT, NAME=SSLAVE\n")
        for k in range(4):
            if any(kk == k for _, kk in slave): f.write("SS%d, S%d\n" % (k + 1, k + 1))
        f.write("*NSET, NSET=IFACE\n"); [f.write("%d,\n" % n) for n in sorted(iface)]
        f.write("*TIE, NAME=REFINE, ADJUST=NO\nSSLAVE, SMASTER\n")
        allc = set()
        for k, (ref, nodes) in enumerate(R2):
            f.write("*NSET, NSET=B%d\n" % k); [f.write("%d,\n" % n) for n in nodes]; allc.update(nodes)
            f.write("*NSET, NSET=RB%d\n%d,\n" % (k, ref))
            f.write("*KINEMATIC COUPLING, REF NODE=RB%d\nB%d, 1, 3\n" % (k, k))
        for k, (ref, nodes) in enumerate(R3):
            f.write("*NSET, NSET=L%d\n" % k); [f.write("%d,\n" % n) for n in nodes]; allc.update(nodes)
            f.write("*SURFACE, TYPE=NODE, NAME=LS%d\nL%d, 1.0\n" % (k, k))
            f.write("*COUPLING, CONSTRAINT NAME=CL%d, REF NODE=%d, SURFACE=LS%d\n*DISTRIBUTING, WEIGHTING METHOD=UNIFORM\n1, 6\n" % (k, ref, k))
        f.write("*NSET, NSET=COUPLED\n"); [f.write("%d,\n" % n) for n in sorted(far_ref)]
        f.write("*BOUNDARY\n"); [f.write("%d, 1, 6\n" % r) for r in SPC]
        names = {1: "VER", 2: "HOR", 3: "DIA"}
        f.write("*STEP, NAME=GE4, PERTURBATION\n*STATIC\n")
        for k, (sid, node, mag, v) in enumerate(F):
            f.write("*LOAD CASE, NAME=%s\n*CLOAD\n" % names.get(k + 1, "F%d" % k))
            for d in range(3):
                if abs(v[d]) > 0: f.write("%d, %d, %.8g\n" % (node, d + 1, mag * v[d]))
            f.write("*END LOAD CASE\n")
        for sid, node, mag, v in M:
            f.write("*LOAD CASE, NAME=TOR\n*CLOAD\n")
            for d in range(3):
                if abs(v[d]) > 0: f.write("%d, %d, %.8g\n" % (node, d + 4, mag * v[d]))
            f.write("*END LOAD CASE\n")
        f.write("*OUTPUT, FIELD\n*ELEMENT OUTPUT, ELSET=SOLID, POSITION=NODES\nS\n*NODE OUTPUT\nU\n*END STEP\n")


if __name__ == "__main__":
    build(sys.argv[1], sys.argv[2], sys.argv[3])
