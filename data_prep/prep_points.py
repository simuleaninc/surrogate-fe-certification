# Extract DeepJEB surface meshes and SimJEB OBJ meshes; sample point clouds; compute geometric descriptors.
import os
A5_ROOT = os.environ.get("A5_ROOT", os.getcwd())  # repository root; run scripts from there or set A5_ROOT
import os, sys, tarfile, zipfile, io, json, numpy as np, trimesh
BASE = os.path.join(A5_ROOT, "data")
NPTS = 2048
SEEDKEY = None
rng = np.random.default_rng(0)
CENTER = np.array([0.0, -70.0, 20.0])   # common frame of the GE bracket interfaces (mm); fixed, not per design
SCALE = 100.0

def descriptors(m):
    # concave-edge curvature proxy: dihedral angle / centroid distance on concave adjacencies (1/mm)
    ang = m.face_adjacency_angles
    conv = m.face_adjacency_convex
    c = m.triangles_center[m.face_adjacency]
    d = np.linalg.norm(c[:, 0] - c[:, 1], axis=1) + 1e-9
    k = (ang / d)[~conv]
    w = m.area_faces[m.face_adjacency[~conv]].sum(1)
    if len(k) == 0:
        return [0.0, 0.0, 0.0]
    o = np.argsort(k); cw = np.cumsum(w[o]) / w.sum()
    ko = k[o]; p95 = ko[min(np.searchsorted(cw, 0.95), len(ko) - 1)]; p99 = ko[min(np.searchsorted(cw, 0.99), len(ko) - 1)]
    return [float(p95), float(p99), float(len(k) / max(len(ang), 1))]

def sample(m):
    pts, fid = trimesh.sample.sample_surface(m, NPTS, seed=int(rng.integers(1 << 31)) if SEEDKEY is None else SEEDKEY)
    nrm = m.face_normals[fid]
    return np.hstack([(pts - CENTER) / SCALE, nrm]).astype(np.float32)

def run(name, it):
    ids, P, D = [], [], []
    for key, m in it:
        try:
            if isinstance(m, trimesh.Scene): m = m.dump(concatenate=True)
            pp = sample(m)
            cm = (np.asarray(m.center_mass) - CENTER) if m.is_volume else (m.centroid - CENTER)
            I = np.linalg.eigvalsh(m.moment_inertia) if m.is_volume else np.zeros(3)
            dd = descriptors(m) + [float(m.area), float(abs(m.volume))] + list(map(float, cm)) + list(map(float, np.sort(np.abs(I)))) + [float(m.is_volume)]
            P.append(pp); D.append(dd); ids.append(key)
        except Exception as e:
            print("FAIL", key, e, flush=True)
        if len(ids) % 100 == 0: print(name, len(ids), flush=True)
    np.savez_compressed(os.path.join(BASE, name + "_points.npz"), ids=np.array(ids), P=np.stack(P), D=np.array(D, dtype=np.float64))
    print("SAVED", name, len(ids), flush=True)

def deepjeb():
    tf = tarfile.open(os.path.join(BASE, "deepjeb", "SurfaceMesh.tar.gz"), "r:gz")
    for mem in tf:
        if mem.isfile() and mem.name.lower().endswith(".stl"):
            key = os.path.splitext(os.path.basename(mem.name))[0]
            yield key, trimesh.load(io.BytesIO(tf.extractfile(mem).read()), file_type="stl")

def simjeb():
    zf = zipfile.ZipFile(os.path.join(BASE, "simjeb", "SimJEB_surfmesh_obj.zip"))
    for n in zf.namelist():
        if n.lower().endswith(".obj"):
            key = os.path.splitext(os.path.basename(n))[0]
            yield key, trimesh.load(io.BytesIO(zf.read(n)), file_type="obj", force="mesh")

def _work(args):
    key, raw, ftype = args
    try:
        global SEEDKEY
        SEEDKEY = __import__("zlib").crc32(key.encode()) % (1 << 31)
        m = trimesh.load(io.BytesIO(raw), file_type=ftype, force="mesh")
        pp = sample(m)
        cm = (np.asarray(m.center_mass) - CENTER) if m.is_volume else (m.centroid - CENTER)
        I = np.linalg.eigvalsh(m.moment_inertia) if m.is_volume else np.zeros(3)
        dd = descriptors(m) + [float(m.area), float(abs(m.volume))] + list(map(float, cm)) + list(map(float, np.sort(np.abs(I)))) + [float(m.is_volume)]
        return key, pp, dd
    except Exception as e:
        return key, None, str(e)

def raw_deepjeb():
    tf = tarfile.open(os.path.join(BASE, "deepjeb", "SurfaceMesh.tar.gz"), "r:gz")
    for mem in tf:
        if mem.isfile() and mem.name.lower().endswith(".stl"):
            yield os.path.splitext(os.path.basename(mem.name))[0], tf.extractfile(mem).read(), "stl"

if __name__ == "__main__":
    which = sys.argv[1]
    if which == "deepjeb_par":
        from multiprocessing import Pool
        ids, P, D = [], [], []
        with Pool(16) as pool:
            for key, pp, dd in pool.imap(_work, raw_deepjeb(), chunksize=4):
                if pp is None: print("FAIL", key, dd, flush=True); continue
                ids.append(key); P.append(pp); D.append(dd)
                if len(ids) % 200 == 0: print("deepjeb", len(ids), flush=True)
        np.savez_compressed(os.path.join(BASE, "deepjeb_points.npz"), ids=np.array(ids), P=np.stack(P), D=np.array(D, dtype=np.float64))
        print("SAVED deepjeb", len(ids), flush=True)
    else:
        run(which, deepjeb() if which == "deepjeb" else simjeb())
