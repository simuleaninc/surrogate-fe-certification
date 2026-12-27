"""Bootstrap intervals of the design-level results (network): 1,000 resamples of the 496 designs, each with 120 halvings.
With few halvings per resample the halving noise widens the interval, so their number matters."""
import json, sys, numpy as np, pandas as pd
sp = json.load(open("raw/splits.json")); pool = sorted(sp["cal"] + sp["test_id"]); LC = ["ver", "hor", "dia", "tor"]
d = pd.read_csv("far6/predictions.csv", dtype={"id": str}); d = d[(d.model == "pointnet") & d.set.isin(["cal", "test_id"])]
Y = d[d.seed == 0].pivot(index="id", columns="lc", values="y_true")[LC].loc[pool].values
P = [d[d.seed == s].pivot(index="id", columns="lc", values="y_pred")[LC].loc[pool].values for s in range(3)]
SS = (250, 350, 450, 587); MH = {(s, S): np.log(P[s] / S).max(1) for s in range(3) for S in SS}; F = {S: (Y > S).any(1) for S in SS}
def one(mh, f, c, t):
    a = np.sort(mh[c][f[c]]); b = np.sort(mh[c][~f[c]]); k = int(np.floor((len(a) + 1) * .05)); q = int(np.ceil((len(b) + 1) * .95))
    tp = a[k - 1] if k >= 1 else -np.inf; tf = b[q - 1] if q <= len(b) else np.inf; m = mh[t]; ft = f[t]
    fa = m > tf; pa = (m < tp) & ~fa; return pa.mean(), fa.mean(), (pa & ft).sum() / max(ft.sum(), 1)
def run(B, R, seed=5):
    rng = np.random.default_rng(seed); n = len(pool); o = np.zeros((B, 4, 3))
    for b in range(B):
        w = np.bincount(rng.integers(0, n, n), minlength=n); acc = np.zeros((4, 3))
        for r in range(R):
            p = rng.permutation(n); c, t = np.repeat(p[:n // 2], w[p[:n // 2]]), np.repeat(p[n // 2:], w[p[n // 2:]]); s = r % 3
            for i, S in enumerate(SS): acc[i] += one(MH[s, S], F[S], c, t)
        o[b] = acc / R
    return o
B, R = int(sys.argv[1]), int(sys.argv[2]); o = run(B, R); ci = lambda x: np.percentile(x, [2.5, 97.5]); out = {}
for i, S in enumerate(SS):
    a, f, c = o[:, i].T; out[S] = dict(fe=ci(1248 - 1000 * (a + f)).round(0).tolist(), fe_passonly=ci(1248 - 1000 * a).round(0).tolist(), cond=ci(c).round(3).tolist(), mean_fe=float(1248 - 1000 * (a + f).mean())); print(S, out[S])
if len(sys.argv) > 3: json.dump(out, open(sys.argv[3], "w"), indent=1)
