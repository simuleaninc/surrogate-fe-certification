# Convert DeepJEB OptiStruct decks (GRID, CTETRA-10, RBE2, RBE3, FORCE, MOMENT, SPC, MAT1) to Abaqus .inp,
# at the original mesh (L0) and at an exact h/2 refinement (L1: each quadratic tet split into 8 quadratic tets,
# new nodes placed with the parent's quadratic shape functions so the discretized geometry is unchanged).
import os, sys, numpy as np
def fld(line, i):
    return line[8 * i: 8 * i + 8].strip()
def fnum(s):
    s = s.strip()
    if not s: return 0.0
    try: return float(s)
    except ValueError:
        for k in range(len(s) - 1, 0, -1):
            if s[k] in "+-" and s[k - 1] not in "eE":
                return float(s[:k] + "e" + s[k:])
        raise
def parse(path):
    lines = open(path, errors="ignore").read().splitlines()
    cards, cur = [], None
    for l in lines:
        if l.startswith("$") or not l.strip(): continue
        if l.startswith("+") and cur is not None:
            cur += [fld(l, i) for i in range(1, 9)]
        else:
            if cur is not None: cards.append(cur)
            cur = [fld(l, i) for i in range(0, 9)] if l[:1].isalpha() else None
    if cur is not None: cards.append(cur)
    X, T, R2, R3, F, M, SPC, mat = {}, [], [], [], [], [], [], None
    for c in cards:
        k = c[0]
        if k == "GRID": X[int(c[1])] = [fnum(c[3]), fnum(c[4]), fnum(c[5])]
        elif k == "CTETRA": T.append([int(v) for v in c[3:13]])
        elif k == "RBE2": R2.append((int(c[2]), [int(v) for v in c[4:] if v]))
        elif k == "RBE3":
            ref = int(c[3]); nodes = [int(v) for v in c[7:] if v and v.isdigit()]
            R3.append((ref, nodes))
        elif k == "FORCE": F.append((int(c[1]), int(c[2]), fnum(c[4]), [fnum(c[5]), fnum(c[6]), fnum(c[7])]))
        elif k == "MOMENT": M.append((int(c[1]), int(c[2]), fnum(c[4]), [fnum(c[5]), fnum(c[6]), fnum(c[7])]))
        elif k == "SPC": SPC.append(int(c[2]))
        elif k == "MAT1": mat = (fnum(c[2]), fnum(c[4]))
    return X, np.array(T, dtype=np.int64), R2, R3, F, M, SPC, mat

# quadratic tet shape functions (corner 1..4, mid 12,23,31,14,24,34) in barycentric L
def N10(L):
    L1, L2, L3, L4 = L
    return np.array([L1 * (2 * L1 - 1), L2 * (2 * L2 - 1), L3 * (2 * L3 - 1), L4 * (2 * L4 - 1),
                     4 * L1 * L2, 4 * L2 * L3, 4 * L3 * L1, 4 * L1 * L4, 4 * L2 * L4, 4 * L3 * L4])
# parent local "vertex" positions of the 10 nodes in barycentric coordinates
BV = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [.5, .5, 0, 0], [0, .5, .5, 0], [.5, 0, .5, 0],
               [.5, 0, 0, .5], [0, .5, 0, .5], [0, 0, .5, .5]], float)
def _refine(X, T, force=None):
    Xn = dict(X); nid = max(X) + 1; key2id = {}
    out = []
    for ip, t in enumerate(T):
        P = np.array([X[n] for n in t])
        # 8 linear children in terms of parent's 10 nodes (indices 0..9)
        a, b, c, d, ab, bc, ca, ad, bd, cd = range(10)
        diag = [((ab, cd), (ca, bd), (ad, bc))]
        dl = [np.linalg.norm(P[i] - P[j]) for i, j in diag[0]]
        k = int(np.argmin(dl)) if not force or ip not in force else force[ip]; p, q = diag[0][k]
        kids = [(a, ab, ca, ad), (ab, b, bc, bd), (ca, bc, c, cd), (ad, bd, cd, d)]
        oct_ = {0: [(ab, cd), [(ab, bc, ca, cd), (ab, ca, ad, cd), (ab, ad, bd, cd), (ab, bd, bc, cd)]],
                1: [(ca, bd), [(ca, ab, bc, bd), (ca, bc, cd, bd), (ca, cd, ad, bd), (ca, ad, ab, bd)]],
                2: [(ad, bc), [(ad, ab, ca, bc), (ad, ca, cd, bc), (ad, cd, bd, bc), (ad, bd, ab, bc)]]}[k][1]
        for ch in kids + oct_:
            v = list(ch)
            # orientation check (positive volume with straight-edge approx)
            A, B, C, D = (P[i] for i in v)
            if np.dot(np.cross(B - A, C - A), D - A) < 0: v[1], v[2] = v[2], v[1]
            gl = [t[i] for i in v]
            mids = []
            for (i, j) in [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)]:
                key = (min(gl[i], gl[j]), max(gl[i], gl[j]))
                if key not in key2id:
                    Lm = 0.5 * (BV[v[i]] + BV[v[j]])
                    Xn[nid] = list(N10(Lm) @ P); key2id[key] = nid; nid += 1
                mids.append(key2id[key])
            out.append(gl + mids)
    return Xn, np.array(out, dtype=np.int64)

def _dN(r, s, t):
    l = 1 - r - s - t
    return np.array([[1 - 4 * l] * 3, [4 * r - 1, 0, 0], [0, 4 * s - 1, 0], [0, 0, 4 * t - 1], [4 * (l - r), -4 * r, -4 * r], [4 * s, 4 * r, 0],
                     [-4 * s, 4 * (l - s), -4 * s], [-4 * t, -4 * t, 4 * (l - t)], [4 * t, 0, 4 * r], [0, 4 * t, 4 * s]])
def min_detj(X, T):
    """smallest Jacobian determinant of each C3D10 element over its four integration points"""
    P = np.zeros((max(X) + 1, 3)); P[list(X)] = np.array(list(X.values()))
    a, b = 0.58541020, 0.13819660
    return np.min([np.linalg.det(np.einsum("eni,nj->eij", P[T], _dN(*g))) for g in ((b, b, b), (a, b, b), (b, a, b), (b, b, a))], axis=0)
def refine(X, T):
    """Eightfold split along the shortest interior diagonal. A parent whose split holds an inverted child is split along
    the diagonal with the largest minimum Jacobian instead. The diagonal lies inside the parent, so faces still match."""
    X1, T1 = _refine(X, T); bad = np.unique(np.where(min_detj(X1, T1) <= 0)[0] // 8)
    if len(bad) == 0: return X1, T1
    force = {}
    for p in bad:
        sc = []
        for k in range(3):
            xs, ts = _refine({int(n): X[int(n)] for n in T[p]}, T[p:p + 1], {0: k}); sc.append(min_detj(xs, ts).min())
        force[int(p)] = int(np.argmax(sc)); print("parent", int(p), "diagonal scores", np.round(sc, 6), flush=True)
    X1, T1 = _refine(X, T, force); assert (min_detj(X1, T1) > 0).all()
    return X1, T1

def exterior_faces(T):
    """six-node exterior faces (three corners, three mid-side nodes) of a C3D10 mesh"""
    f6 = [(0, 1, 2, 4, 5, 6), (0, 1, 3, 4, 8, 7), (1, 2, 3, 5, 9, 8), (0, 2, 3, 6, 9, 7)]
    A = np.concatenate([T[:, list(f)] for f in f6]); k = np.sort(A[:, :3], axis=1)
    _, i, c = np.unique(k, axis=0, return_index=True, return_counts=True)
    return A[i[c == 1]]
def extend_couplings(T, T1, R):
    """Coupled node lists on the split mesh. Every surface face of the dataset mesh whose six nodes are coupled is split into
    four faces, and all nodes of these four faces are coupled, so the held or loaded surface is the same on each mesh."""
    S0, S1 = exterior_faces(T), exterior_faces(T1); out = []
    for ref, nodes in R:
        n = np.array(sorted(set(nodes)), dtype=np.int64)
        full = np.isin(S0, n).all(axis=1); p = S0[full]; a, b, c, ab, bc, ca = p.T
        # corners of the four faces of each fully coupled parent face (a face that is coupled only in part stays as it is)
        keys = np.sort(np.vstack([np.c_[a, ab, ca], np.c_[b, ab, bc], np.c_[c, bc, ca], np.c_[ab, bc, ca]]), axis=1)
        code = lambda k: k[:, 0].astype(object) * 10 ** 18 + k[:, 1].astype(object) * 10 ** 9 + k[:, 2].astype(object)
        cand = np.where(np.isin(S1[:, :3], n).all(axis=1))[0]; ks = set(code(keys)); ck = code(np.sort(S1[cand][:, :3], axis=1))
        child = np.zeros(len(S1), bool); child[cand[[x in ks for x in ck]]] = True
        assert child.sum() == 4 * full.sum(), "child faces %d, parent faces %d" % (child.sum(), full.sum())
        out.append((ref, [int(v) for v in np.union1d(n, S1[child])]))
    return out

def write_inp(path, X, T, R2, R3, F, M, SPC, mat, title, far_ref=None):
    E, nu = mat
    with open(path, "w") as f:
        f.write("*HEADING\n%s\n*NODE\n" % title)
        for n, x in sorted(X.items()): f.write("%d, %.8g, %.8g, %.8g\n" % (n, x[0], x[1], x[2]))
        f.write("*ELEMENT, TYPE=C3D10, ELSET=SOLID\n")
        for i, t in enumerate(T, 1): f.write("%d, " % i + ", ".join(str(v) for v in t) + "\n")
        f.write("*SOLID SECTION, ELSET=SOLID, MATERIAL=TI64\n,\n*MATERIAL, NAME=TI64\n*ELASTIC\n%g, %g\n" % (E, nu))
        allc = set()
        for k, (ref, nodes) in enumerate(R2):
            f.write("*NSET, NSET=B%d\n" % k); [f.write("%d,\n" % n) for n in nodes]; allc.update(nodes)
            f.write("*NSET, NSET=RB%d\n%d,\n" % (k, ref))
            f.write("*KINEMATIC COUPLING, REF NODE=RB%d\nB%d, 1, 3\n" % (k, k))
        for k, (ref, nodes) in enumerate(R3):
            f.write("*NSET, NSET=L%d\n" % k); [f.write("%d,\n" % n) for n in nodes]; allc.update(nodes)
            f.write("*SURFACE, TYPE=NODE, NAME=LS%d\nL%d, 1.0\n" % (k, k))
            f.write("*COUPLING, CONSTRAINT NAME=CL%d, REF NODE=%d, SURFACE=LS%d\n*DISTRIBUTING, WEIGHTING METHOD=UNIFORM\n1, 6\n" % (k, ref, k))
        # COUPLED holds the coupled nodes of the dataset mesh on every level, so that the 6 mm region is the same
        f.write("*NSET, NSET=COUPLED\n"); [f.write("%d,\n" % n) for n in sorted(far_ref or allc)]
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
    deck, outdir = sys.argv[1], sys.argv[2]
    name = os.path.splitext(os.path.basename(deck))[0]
    X, T, R2, R3, F, M, SPC, mat = parse(deck)
    print(name, "nodes", len(X), "tets", len(T), "RBE2", len(R2), "RBE3", len(R3), "F", len(F), "M", len(M), "mat", mat, flush=True)
    write_inp(os.path.join(outdir, "dj_%s_L0.inp" % name), X, T, R2, R3, F, M, SPC, mat, name + " L0")
    X1, T1 = refine(X, T)
    print(name, "L1 nodes", len(X1), "tets", len(T1), flush=True)
    far_ref = set(n for _, v in R2 + R3 for n in v)
    E2, E3 = extend_couplings(T, T1, R2), extend_couplings(T, T1, R3)
    print(name, "coupled nodes L0", [len(v) for _, v in R2 + R3], "L1", [len(v) for _, v in E2 + E3], flush=True)
    write_inp(os.path.join(outdir, "dj_%s_L1.inp" % name), X1, T1, E2, E3, F, M, SPC, mat, name + " L1", far_ref)
