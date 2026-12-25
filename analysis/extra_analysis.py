"""Revision analyses (reviewer points):
A  design-level (simultaneous) certification over the four load cases
B  per-class sample sizes, failing-check counts, Beta law of training-conditional coverage
C  far-field radius sensitivity (r > 3, 6, 10 mm) with gradient boosting retrained here
D  within-DeepJEB geometry shift (same solver, mesh rules and label definition)
usage: python extra_analysis.py   (reads far6/, raw/, field_peaks.csv; writes rev/)"""
import os, json, time, numpy as np, pandas as pd
from scipy.stats import beta as Beta
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from conformal_analysis import conf_quantile, conf_quantile_lo, load, weighted_quantile_conformal

LC = ["ver", "hor", "dia", "tor"]
os.makedirs("rev", exist_ok=True)
R = int(os.environ.get("R", 300))
df, edges = load("far6/predictions.csv", "far6/desc_deepjeb.csv", "far6/desc_simjeb.csv")

# ---------------------------------------------------------------- helpers -----------------------------------------
def wide(g):
    """design x load-case matrices of y, yhat (rows: sorted ids)."""
    y = g.pivot(index="id", columns="lc", values="y_true")[LC]
    p = g.pivot(index="id", columns="lc", values="y_pred")[LC]
    k = g.groupby("id").ktc.first()
    return y.index.values, y.values, p.values, k.loc[y.index].values

def design_metrics(dec, Y, S):
    fail = (Y > S).any(1); n = len(dec)
    pas, fa, de = dec == "pass", dec == "fail", dec == "defer"
    return dict(d_auto=float(np.mean(~de)), d_pass=float(np.mean(pas)), d_fail=float(np.mean(fa)), d_fail_rate=float(np.mean(fail)),
                d_fs_joint=float(np.mean(pas & fail)), d_fs_cond=float(np.mean(pas[fail])) if fail.any() else np.nan,
                d_fu_cond=float(np.mean(fa[~fail])) if (~fail).any() else np.nan, n_test=n, n_fail_test=int(fail.sum()))

def check_level_to_design(Pc, Pl, S, qh, ql):
    """per-check factors -> design decision: pass if all four pass, fail if any certified fail, else defer."""
    passc = Pc * np.exp(qh)[None, :] <= S
    failc = Pc * np.exp(ql)[None, :] > S
    return np.where(failc.any(1), "fail", np.where(passc.all(1), "pass", "defer"))

# ---------------------------------------------------------------- A: design-level certification ---------------------
def exp_design(df, alphas=(0.05,), allows=(250, 350, 450, 587), R=R, seed=11):
    rng = np.random.default_rng(seed); rows = []
    for (model, sd), g in df[df.set.isin(["cal", "test_id"])].groupby(["model", "seed"]):
        ids, Y, P, K = wide(g)
        # per-load-case scale for the standardized max score, from data never used here (DeepJEB OOD sets)
        o = df[(df.model == model) & (df.seed == sd) & df.set.isin(["ood_latent", "ood_performance"])]
        sig = np.array([o[o.lc == l].s.std() for l in LC])
        Ls = np.log(Y) - np.log(P)
        for r in range(R):
            perm = rng.permutation(len(ids)); c, t = perm[: len(ids) // 2], perm[len(ids) // 2:]
            for a in alphas:
                for S in allows:
                    out = {}
                    # 1 per-check factor per load case at alpha (no multiplicity control)
                    qh = np.array([conf_quantile(Ls[c, j], a) for j in range(4)]); ql = np.array([conf_quantile_lo(Ls[c, j], a) for j in range(4)])
                    out["per-check (α)"] = check_level_to_design(P[t], None, S, qh, ql)
                    # 2 Bonferroni: alpha/4 per load case
                    qh = np.array([conf_quantile(Ls[c, j], a / 4) for j in range(4)]); ql = np.array([conf_quantile_lo(Ls[c, j], a / 4) for j in range(4)])
                    out["Bonferroni (α/4)"] = check_level_to_design(P[t], None, S, qh, ql)
                    # 3 simultaneous standardized max score
                    q = conf_quantile((Ls[c] / sig).max(1), a); qm = conf_quantile_lo((Ls[c] / sig).min(1), a)
                    out["simultaneous max-score"] = check_level_to_design(P[t], None, S, sig * q, sig * qm)
                    # 4 design-level outcome-conditional: margin m = max_l log(yhat/S)
                    mh = np.log(P / S).max(1); fail = (Y > S).any(1)
                    tp = conf_quantile_lo(mh[c][fail[c]], a); tf = conf_quantile(mh[c][~fail[c]], a)
                    out["design outcome-conditional"] = np.where(mh[t] > tf, "fail", np.where(mh[t] < tp, "pass", "defer"))
                    # 5 as 4, with the rank chosen so that the bound holds for 90% of calibration sets (exact Beta law)
                    nf = int(fail[c].sum()); ks = np.arange(1, nf + 1); ok = ks[Beta.cdf(a, ks, nf + 1 - ks) >= 0.90] if nf else []
                    tp90 = np.sort(mh[c][fail[c]])[ok.max() - 1] if len(ok) else -np.inf
                    out["design label-conditional, 90% confidence"] = np.where(mh[t] > tf, "fail", np.where(mh[t] < tp90, "pass", "defer"))
                    for k, dec in out.items():
                        m = design_metrics(dec, Y[t], S); m.update(model=model, seed=sd, rep=r, alpha=a, allow=S, rule=k,
                                                                  n_cal_fail=int(fail[c].sum()))
                        rows.append(m)
    return pd.DataFrame(rows)

# ---------------------------------------------------------------- B: class sizes and Beta law -----------------------
def class_sizes(df, allows=(250, 350, 450, 587), alpha=0.05):
    g = df[df.set.isin(["cal", "test_id"]) & (df.model == "pointnet") & (df.seed == 0)]
    rows = []
    for (lc, k), h in g.groupby(["lc", "ktc"]):
        n = len(h) // 2            # calibration half in each resplit
        l = int(np.floor((n + 1) * alpha))
        rows.append(dict(lc=lc, ktc=int(k), n_pool=len(h), n_cal_half=n, beta_p05=Beta.ppf(0.05, n + 1 - l, l), beta_mean=(n + 1 - l) / (n + 1),
                         **{"fail_frac_S%d" % S: float(np.mean(h.y_true > S)) for S in allows}))
    for lc, h in g.groupby("lc"):
        n = len(h) // 2; l = int(np.floor((n + 1) * alpha))
        rows.append(dict(lc=lc, ktc=-1, n_pool=len(h), n_cal_half=n, beta_p05=Beta.ppf(0.05, n + 1 - l, l), beta_mean=(n + 1 - l) / (n + 1),
                         **{"fail_frac_S%d" % S: float(np.mean(h.y_true > S)) for S in allows},
                         **{"n_fail_cal_half_S%d" % S: float(np.sum(h.y_true > S) / 2) for S in allows}))
    return pd.DataFrame(rows)

# ---------------------------------------------------------------- C: far-field radius sensitivity -------------------
def exp_radius(R=200, alpha=0.05, S_q=0.80):
    fp = pd.read_csv("field_peaks.csv", dtype={"id": str}).drop_duplicates(["id", "lc"])
    desc = pd.read_csv("far6/desc_deepjeb.csv", dtype={"id": str}).set_index("id")
    sp = json.load(open("raw/splits.json"))
    dcols = [c for c in desc.columns]
    rows = []; tim = {}
    for lab in ["peak_far3", "peak_far6", "peak_far10", "peak_all"]:
        pv = fp.pivot(index="id", columns="lc", values=lab)[LC]
        def XY(ids):
            ids = [i for i in ids if i in pv.index and i in desc.index]
            X = np.vstack([np.hstack([desc.loc[ids, dcols].values.astype(float), np.tile(np.eye(4)[j], (len(ids), 1))]) for j in range(4)])
            y = np.concatenate([pv.loc[ids, l].values for l in LC]); lcv = np.repeat(np.arange(4), len(ids)); idv = np.tile(ids, 4)
            return X, y, lcv, idv
        Xtr, ytr, _, _ = XY(sp["train"]); Xp, yp, lp, ip = XY(sp["cal"] + sp["test_id"])
        S = float(np.quantile(ytr, S_q))   # allowable exceeded by 20% of training checks
        for sd in range(3):
            gb = HistGradientBoostingRegressor(max_iter=600, learning_rate=0.05, max_leaf_nodes=31, random_state=sd).fit(Xtr, np.log(ytr))
            t0 = time.perf_counter(); pr = np.exp(gb.predict(Xp)); tim[lab] = (time.perf_counter() - t0) / (len(Xp) / 4)
            s = np.log(yp) - np.log(pr); ids = np.array(sorted(set(ip))); rng = np.random.default_rng(sd)
            gam = [np.exp(conf_quantile(s[lp == j], alpha)) for j in range(4)]
            for r in range(R):
                cal = set(rng.permutation(ids)[: len(ids) // 2]); ic = np.array([i in cal for i in ip])
                qh = np.array([conf_quantile(s[ic & (lp == j)], alpha) for j in range(4)])
                tst = ~ic; cov = np.mean(s[tst] <= qh[lp[tst]]); pas = pr[tst] * np.exp(qh[lp[tst]]) <= S; fl = yp[tst] > S
                rows.append(dict(label=lab, seed=sd, rep=r, S=S, coverage=cov, auto_pass=np.mean(pas), fs_cond=np.mean(pas[fl]) if fl.any() else np.nan,
                                 mare=float(np.mean(np.abs(pr / yp - 1))), **{"gamma_" + LC[j]: gam[j] for j in range(4)}))
    return pd.DataFrame(rows), tim

# ---------------------------------------------------------------- D: geometry shift within DeepJEB -----------------
def exp_geoshift(df, alpha=0.05, S=350, Ns=(0, 20, 40), R=200, seed=5):
    desc = pd.read_csv("far6/desc_deepjeb.csv", dtype={"id": str}).set_index("id")
    rows = []
    for model, sd in [("pointnet", 0), ("pointnet", 1), ("pointnet", 2)]:
        g = df[(df.model == model) & (df.seed == sd) & (df.set != "simjeb")].drop_duplicates(["id", "lc"])
        ids = np.array(sorted(g.id.unique()))
        for var in ["k99_hard", "k99_soft"]:
            v = desc.loc[ids, "k99"].astype(float).values; z = (v - v.mean()) / v.std()
            if var == "k99_hard":     # disjoint supports: lower half -> upper quartile
                src, tgt = ids[v <= np.quantile(v, 0.5)], ids[v >= np.quantile(v, 0.75)]
            else:                     # overlapping supports: P(target) = sigmoid(2 z)
                u = np.random.default_rng(99).random(len(ids)); it = u < 1 / (1 + np.exp(-2 * z))
                src, tgt = ids[~it], ids[it]
            X = desc[[c for c in desc.columns]].astype(float)
            Xs = (X - X.loc[ids].mean()) / X.loc[ids].std()
            Z = np.vstack([Xs.loc[src].values, Xs.loc[tgt].values]); lab = np.r_[np.zeros(len(src)), np.ones(len(tgt))]
            clf = LogisticRegression(C=1.0, max_iter=2000).fit(Z, lab)
            pw = np.clip(clf.predict_proba(Xs.loc[src].values)[:, 1], 1e-6, 1 - 1e-6); wc = pw / (1 - pw); ess = wc.sum() ** 2 / (wc ** 2).sum()
            ptall = pd.Series(np.clip(clf.predict_proba(Xs.loc[tgt].values)[:, 1], 1e-6, 1 - 1e-6), index=tgt); wtall = ptall / (1 - ptall)
            rng = np.random.default_rng(seed)
            for r in range(R):
                tperm = rng.permutation(tgt)
                for N in Ns:
                    few, tst = tperm[:N], tperm[N:]
                    for method in ((["unweighted", "weighted"] if r < 20 else ["unweighted"]) if N == 0 else ["few-shot"]):
                        for j, l in enumerate(LC):
                            gl = g[g.lc == l].set_index("id")
                            if method == "few-shot":
                                q = conf_quantile(gl.loc[few, "s"].values, alpha)
                                qv = np.full(len(tst), q)
                            elif method == "unweighted":
                                q = conf_quantile(gl.loc[src, "s"].values, alpha); qv = np.full(len(tst), q)
                            else:
                                qv = np.array([weighted_quantile_conformal(gl.loc[src, "s"].values, wc, w, alpha) for w in wtall.loc[tst].values])
                            st = gl.loc[tst]; pas = st.y_pred.values * np.exp(qv) <= S; fl = st.y_true.values > S
                            rows.append(dict(model=model, seed=sd, var=var, rep=r, N=N, method=method, lc=l, coverage=np.mean(st.s.values <= qv),
                                             automation_pass=np.mean(pas), fs_cond=np.mean(pas[fl]) if fl.any() else np.nan,
                                             ess=ess if method == "weighted" else np.nan, n_src=len(src), n_tgt=len(tgt)))
    return pd.DataFrame(rows)

if __name__ == "__main__":
    t = time.time()
    class_sizes(df).to_csv("rev/class_sizes.csv", index=False); print("B done", flush=True)
    d = exp_design(df); d.to_csv("rev/design_raw.csv", index=False)
    d.groupby(["model", "alpha", "allow", "rule"]).agg(["mean", lambda x: np.nanpercentile(x, 5), lambda x: np.nanpercentile(x, 95)]).to_csv("rev/design_summary.csv")
    print("A done %.0f s" % (time.time() - t), flush=True)
    rr, tim = exp_radius(); rr.to_csv("rev/radius_raw.csv", index=False); json.dump(tim, open("rev/gb_pred_time_per_design.json", "w"))
    print("C done %.0f s" % (time.time() - t), flush=True)
    gs = exp_geoshift(df); gs.to_csv("rev/geoshift_raw.csv", index=False)
    print("D done %.0f s" % (time.time() - t), flush=True)
