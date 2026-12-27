"""Further checks: fixed calibration/test split, confidence intervals, linear baseline, correctness of certified
fails, exceedance by stress level, comparison with a lognormal model factor, unseen seed shapes."""
import json, os, numpy as np, pandas as pd
from scipy.stats import norm, binomtest
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import HistGradientBoostingRegressor
from conformal_analysis import conf_quantile, conf_quantile_lo, load, LC
os.makedirs("checks", exist_ok=True); out = {}
df, edges = load("far6/predictions.csv", "far6/desc_deepjeb.csv", "far6/desc_simjeb.csv")
sp = json.load(open("raw/splits.json")); pool = sorted(sp["cal"] + sp["test_id"])
fp = pd.read_csv("field_peaks.csv", dtype={"id": str}).drop_duplicates(["id", "lc"])
Yall = fp.pivot(index="id", columns="lc", values="peak_far6")[LC]
D = pd.read_csv("far6/desc_deepjeb.csv", dtype={"id": str}).drop_duplicates("id").set_index("id").astype(float)
tr = [i for i in sp["train"] if i in D.index and i in Yall.index]
lin = np.exp(np.column_stack([LinearRegression().fit(D.loc[tr], np.log(Yall.loc[tr, l])).predict(D.loc[pool]) for l in LC]))
Y = Yall.loc[pool].values; cal = np.isin(pool, sp["cal"]); tst = ~cal
P = {("linear", 0): lin}
for m in ("pointnet", "gboost"):
    for s in (range(3) if m == "pointnet" else [0]):
        P[(m, s)] = df[(df.model == m) & (df.seed == s) & df.set.isin(["cal", "test_id"])].pivot(index="id", columns="lc", values="y_pred")[LC].loc[pool].values
# 1 fixed split: calibrated on the calibration set, tested once on the published in-distribution test set
rows = []
for (m, s), p in P.items():
    L = np.log(Y / p); q = np.array([conf_quantile(L[cal, j], .05) for j in range(4)]); c = L[tst] <= q
    rows.append(dict(model=m, seed=s, coverage=c.mean(), **{"cov_" + LC[j]: c[:, j].mean() for j in range(4)}, k=int(c.sum()), n=c.size,
                     mare=np.abs(p / Y - 1)[tst].mean()))
    for S in (250, 350, 450, 587):
        mh = np.log(p / S).max(1); f = (Y > S).any(1); tp = conf_quantile_lo(mh[cal & f], .05); tf = conf_quantile(mh[cal & ~f], .05)
        rows[-1]["cond%d" % S] = "%d/%d" % (((mh < tp) & f & tst).sum(), (f & tst).sum())
fx = pd.DataFrame(rows); fx.to_csv("checks/fixed_split.csv", index=False); print(fx.to_string())
# 2 design-level rule per surrogate, halvings as in extra_analysis.py; 3 bootstrap over designs
def design(p, Y, S, c, t, a=.05, rule="avg"):
    mh = np.log(p / S).max(1); f = (Y > S).any(1); tp = conf_quantile_lo(mh[c][f[c]], a); tf = conf_quantile(mh[c][~f[c]], a)
    fa = mh[t] > tf; pa = (mh[t] < tp) & ~fa; ft = f[t]
    return pa.mean(), fa.mean(), (pa & ft).sum() / max(ft.sum(), 1), (fa & ~ft).sum(), fa.sum(), (pa & ft).sum(), pa.sum()
def table(p, Y, R, rng, w=None):
    n = len(Y); o = {S: [] for S in (250, 350, 450, 587)}
    for r in range(R):
        perm = rng.permutation(n); c, t = perm[:n // 2], perm[n // 2:]
        if w is not None: c, t = np.repeat(c, w[c]), np.repeat(t, w[t])
        for S in o: o[S].append(design(p, Y, S, c, t))
    r = {}
    for S, v in o.items():
        v = np.array(v, float); m = v.mean(0)
        r[S] = dict(cert_pass=m[0], cert_fail=m[1], cond=m[2], fe=248 + 1000 * (1 - m[0] - m[1]), fe_passonly=248 + 1000 * (1 - m[0]), wrong_fail=v[:, 3].sum() / max(v[:, 4].sum(), 1), fail_in_pass=v[:, 5].sum() / max(v[:, 6].sum(), 1))
    return r
rows = []
for (m, s), p in P.items():
    for S, r in table(p, Y, 300, np.random.default_rng(11)).items(): rows.append(dict(model=m, seed=s, S=S, **r))
tb = pd.DataFrame(rows).groupby(["model", "S"]).mean(numeric_only=True).drop(columns="seed"); tb.to_csv("checks/design_by_model.csv"); print(tb.round(3).to_string())
B = 400; rng = np.random.default_rng(5); bs = []; gb = []
for b in range(B):
    w = np.bincount(rng.integers(0, len(pool), len(pool)), minlength=len(pool)); ix = np.repeat(np.arange(len(pool)), w)
    gb.append([np.mean([np.exp(conf_quantile(np.log(Y / P[("pointnet", s)])[ix, j], .05)) for s in range(3)]) for j in range(4)])
    r = table(P[("pointnet", b % 3)], Y, 12, rng, w); bs.append([[r[S][k] for k in ("fe", "cond", "cert_pass", "fe_passonly")] for S in r])
g = np.array(gb); bs = np.array(bs); ci = lambda a: np.percentile(a, [2.5, 97.5], axis=0)
print("gamma CI", dict(zip(LC, ci(g).T.round(2).tolist()))); out["gamma_ci"] = dict(zip(LC, ci(g).T.round(3).tolist()))
for i, S in enumerate((250, 350, 450, 587)):
    out["ci_%d" % S] = {k: ci(bs[:, i, j]).round(3).tolist() for j, k in enumerate(("fe", "cond", "cert_pass", "fe_passonly"))}; print(S, out["ci_%d" % S], "n fail", int((Y > S).any(1).sum()))
# 4 exceedance by stress level and against a lognormal factor
ex = []
for s in range(3):
    p = P[("pointnet", s)]; L = np.log(Y / p); q = np.array([conf_quantile(L[:, j], .05) for j in range(4)])
    e = L > q; hi = Y > 587; mu, sd = L.mean(0), L.std(0, ddof=1)
    r = dict(seed=s, n_hi=int(hi.sum()), under_hi=(L[hi] > 0).mean(), exc_hi=e[hi].mean(), exc_pred_top=e[p > np.quantile(p, .8)].mean())
    for nm, a in (("nd", .28 * 3.8), ("d", .7 * 3.8)):
        r["ln_" + nm] = np.exp(mu + a * sd).round(3).tolist(); r["exc_" + nm] = (L > mu + a * sd)[:, :3].mean(); r["target_" + nm] = 1 - norm.cdf(a)
    ex.append(r)
print(pd.DataFrame(ex).to_string()); pd.DataFrame(ex).to_csv("checks/stress_level.csv", index=False)
# 5 unseen seed shapes: gradient boosting trained without any design that contains a held-out seed
rng = np.random.default_rng(3); alld = [i for i in sp["train"] + pool if i in D.index and i in Yall.index]; seeds = sorted({x for i in alld for x in i.split("_")})
X = lambda ids: np.vstack([np.hstack([D.loc[ids].values, np.tile(np.eye(4)[j], (len(ids), 1))]) for j in range(4)]); y = lambda ids: np.log(np.concatenate([Yall.loc[ids, l].values for l in LC]))
cv = []
for rep in range(20):
    ho = set(rng.choice(seeds, 40, replace=False)); new = [i for i in alld if set(i.split("_")) <= ho or set(i.split("_")) & ho]; rest = [i for i in alld if i not in set(new)]
    rest = list(rng.permutation(rest)); c = rest[:323]; t = rest[323:]
    M = HistGradientBoostingRegressor(max_iter=300, learning_rate=.05, max_leaf_nodes=31, random_state=0).fit(X(t), y(t))
    sc = (y(c) - M.predict(X(c))).reshape(4, -1); sn = (y(new) - M.predict(X(new))).reshape(4, -1); cv.append(np.mean([np.mean(sn[j] <= conf_quantile(sc[j], .05)) for j in range(4)]))
out["unseen_seed_cov"] = [float(np.mean(cv)), float(np.min(cv)), float(np.max(cv))]; print("unseen seeds", out["unseen_seed_cov"])
json.dump(out, open("checks/checks.json", "w"), indent=1)
