# Train surrogates for peak von Mises stress (4 load cases) on DeepJEB; predict DeepJEB test/OOD splits and SimJEB.
import os
A5_ROOT = os.environ.get("A5_ROOT", os.getcwd())  # repository root; run scripts from there or set A5_ROOT
import os, sys, json, time, numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.ensemble import HistGradientBoostingRegressor
BASE = os.path.join(A5_ROOT, "data")
OUT = os.path.join(BASE, "predictions"); os.makedirs(OUT, exist_ok=True)
LC = ["ver", "hor", "dia", "tor"]
dev = "cuda" if torch.cuda.is_available() else "cpu"
print("device", dev, flush=True)
MODE = sys.argv[1] if len(sys.argv) > 1 else "raw"   # raw: dataset peak labels; far6: peak >6 mm from couplings (field_peaks.csv)
SUF = "" if MODE == "raw" else "_" + MODE

def labels_deepjeb():
    if MODE != "raw":
        fp = pd.read_csv(os.path.join(BASE, "field_peaks.csv"), dtype={"id": str}).drop_duplicates(["id", "lc"])
        pv = fp.pivot(index="id", columns="lc", values="peak_" + MODE).dropna()
        return {k: pv.loc[k, LC].values.astype(float) for k in pv.index}
    df = pd.read_csv(os.path.join(BASE, "deepjeb", "x", "Scalar", "bracket_labels.csv"))
    y = np.stack([np.maximum(df["max_%s_stress(MPa)" % l].values, -df["min_%s_stress(MPa)" % l].values) for l in LC], 1)
    return dict(zip(df["item_name"].astype(str), y))
def labels_simjeb():
    df = pd.read_csv(os.path.join(BASE, "simjeb", "all_bracket_metadata.tab"), sep="\t")
    y = np.stack([df["max_%s_stress" % l].values for l in LC], 1)
    return dict(zip(df["id"].astype(str), y))

dj = np.load(os.path.join(BASE, "deepjeb_points.npz")); sj = np.load(os.path.join(BASE, "simjeb_points.npz"))
ydj, ysj = labels_deepjeb(), labels_simjeb()
meta = os.path.join(BASE, "deepjeb", "x", "Metadata")
tests = {k: set(json.load(open(os.path.join(meta, "test_split_%s.json" % k)))) for k in ["random", "latent", "performance"]}
ids = [str(i) for i in dj["ids"]]
keep = [i for i, k in enumerate(ids) if k in ydj]
rng = np.random.default_rng(2026)
pool = [i for i in keep if not any(ids[i] in t for t in tests.values())]
pool = list(rng.permutation(pool)); ncal = int(0.2 * len(pool))
cal_idx, tr_idx = pool[:ncal], pool[ncal:]
if MODE != "raw":   # reuse the raw-label split so both label types share train/cal/test designs
    sp = json.load(open(os.path.join(OUT, "splits.json"))); pos = {k: i for i, k in enumerate(ids)}
    sets = {k: [pos[x] for x in v if x in pos and x in ydj] for k, v in sp.items()}
    tr_idx, cal_idx = sets["train"], sets["cal"]
else:
  sets = {"train": tr_idx, "cal": cal_idx,
        "test_id": [i for i in keep if ids[i] in tests["random"] and ids[i] not in tests["latent"] | tests["performance"]],
        "ood_latent": [i for i in keep if ids[i] in tests["latent"]],
        "ood_performance": [i for i in keep if ids[i] in tests["performance"]]}
if MODE == "raw": json.dump({k: [ids[i] for i in v] for k, v in sets.items()}, open(os.path.join(OUT, "splits.json"), "w"))
print({k: len(v) for k, v in sets.items()}, flush=True)
Pdj, Ddj = dj["P"], dj["D"]; Ydj = np.stack([ydj[k] if k in ydj else np.full(4, np.nan) for k in ids])
sids = [str(i) for i in sj["ids"]]; skeep = [i for i, k in enumerate(sids) if k in ysj]
Psj, Dsj = sj["P"][skeep], sj["D"][skeep]; Ysj = np.stack([ysj[sids[i]] for i in skeep]); sids = [sids[i] for i in skeep]
logY = np.log(Ydj); mu, sd = np.nanmean(logY[tr_idx], 0), np.nanstd(logY[tr_idx], 0)

class PointNetReg(nn.Module):
    def __init__(s, nd):
        super().__init__()
        s.f = nn.Sequential(nn.Conv1d(6, 64, 1), nn.BatchNorm1d(64), nn.ReLU(), nn.Conv1d(64, 128, 1), nn.BatchNorm1d(128), nn.ReLU(),
                            nn.Conv1d(128, 256, 1), nn.BatchNorm1d(256), nn.ReLU(), nn.Conv1d(256, 512, 1), nn.BatchNorm1d(512), nn.ReLU())
        s.h = nn.Sequential(nn.Linear(512 * 2 + nd, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 4))
    def forward(s, p, d):
        z = s.f(p.transpose(1, 2))
        return s.h(torch.cat([z.max(2)[0], z.mean(2), d], 1))

Dmu, Dsd = Ddj[tr_idx].mean(0), Ddj[tr_idx].std(0) + 1e-9
def dn(D): return ((D - Dmu) / Dsd).astype(np.float32)

def train_pn(seed, epochs=200, npts=1024):
    torch.manual_seed(seed); np.random.seed(seed)
    m = PointNetReg(Ddj.shape[1]).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    X = torch.tensor(Pdj[tr_idx]); Dd = torch.tensor(dn(Ddj[tr_idx])); Y = torch.tensor(((logY[tr_idx] - mu) / sd).astype(np.float32))
    n = len(tr_idx)
    for ep in range(epochs):
        m.train(); perm = torch.randperm(n); tot = 0
        for b in range(0, n, 32):
            ii = perm[b:b + 32]; sel = torch.randint(0, X.shape[1], (npts,))
            p = X[ii][:, sel].to(dev); y = Y[ii].to(dev); d = Dd[ii].to(dev)
            loss = nn.functional.mse_loss(m(p, d), y)
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(ii)
        sch.step()
        if ep % 20 == 0 or ep == epochs - 1: print("seed", seed, "ep", ep, "loss %.4f" % (tot / n), flush=True)
    return m

@torch.no_grad()
def pred_pn(m, P, D):
    m.eval(); out = []
    for b in range(0, len(P), 64):
        out.append(m(torch.tensor(P[b:b + 64]).to(dev), torch.tensor(dn(D[b:b + 64])).to(dev)).cpu().numpy())
    return np.exp(np.concatenate(out) * sd + mu)

def feats(D, lc):  # descriptor model input: descriptors + load-case one-hot
    oh = np.zeros((len(D), 4)); oh[:, lc] = 1
    return np.hstack([D, oh])

rows = []
def store(model, seed, name, idx_or_P, Y, idlist):
    for i, k in enumerate(idlist):
        for j, l in enumerate(LC):
            rows.append([model, seed, name, k, l, float(Y[i, j]), float(idx_or_P[i, j])])

for seed in [0, 1, 2]:
    t0 = time.time(); m = train_pn(seed)
    print("trained pointnet seed", seed, "%.0f s" % (time.time() - t0), flush=True)
    for name, idx in sets.items():
        if name == "train": continue
        store("pointnet", seed, name, pred_pn(m, Pdj[idx], Ddj[idx]), Ydj[idx], [ids[i] for i in idx])
    if MODE == "raw": store("pointnet", seed, "simjeb", pred_pn(m, Psj, Dsj), Ysj, sids)
    torch.save(m.state_dict(), os.path.join(OUT, "pointnet%s_seed%d.pt" % (SUF, seed)))
    # descriptor gradient-boosting model
    Xtr = np.vstack([feats(Ddj[tr_idx], j) for j in range(4)]); ytr = np.concatenate([logY[tr_idx, j] for j in range(4)])
    gb = HistGradientBoostingRegressor(max_iter=600, learning_rate=0.05, max_leaf_nodes=31, random_state=seed).fit(Xtr, ytr)
    def pgb(D): return np.exp(np.stack([gb.predict(feats(D, j)) for j in range(4)], 1))
    for name, idx in sets.items():
        if name == "train": continue
        store("gboost", seed, name, pgb(Ddj[idx]), Ydj[idx], [ids[i] for i in idx])
    if MODE == "raw": store("gboost", seed, "simjeb", pgb(Dsj), Ysj, sids)
    pd.DataFrame(rows, columns=["model", "seed", "set", "id", "lc", "y_true", "y_pred"]).to_csv(os.path.join(OUT, "predictions%s.csv" % SUF), index=False)
    print("saved seed", seed, flush=True)
# descriptors for class definitions
pd.DataFrame(np.hstack([np.array(ids)[:, None], Ddj]), columns=["id", "k95", "k99", "concfrac", "area", "vol", "cmx", "cmy", "cmz", "I1", "I2", "I3", "isvol"]).to_csv(os.path.join(OUT, "desc_deepjeb.csv"), index=False)
pd.DataFrame(np.hstack([np.array(sids)[:, None], Dsj]), columns=["id", "k95", "k99", "concfrac", "area", "vol", "cmx", "cmy", "cmz", "I1", "I2", "I3", "isvol"]).to_csv(os.path.join(OUT, "desc_simjeb.csv"), index=False)
print("ALLDONE", flush=True)
