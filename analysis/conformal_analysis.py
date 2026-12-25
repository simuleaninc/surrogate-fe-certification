"""Certified automation of FEA sign-off with surrogate predictions.

Inputs : predictions.csv (model, seed, set, id, lc, y_true, y_pred), desc_deepjeb.csv, desc_simjeb.csv
Outputs: results/*.json, results/*.csv used by the figures and the manuscript.

Score  : s = log(y_true) - log(y_pred)  (positive = surrogate under-predicts = unsafe direction)
Margin : gamma = exp(q), certified PASS if y_pred * gamma <= allowable
Lower  : certified FAIL if y_pred * exp(q_lo) > allowable
"""
import os, json, numpy as np, pandas as pd

LC = ["ver", "hor", "dia", "tor"]


def conf_quantile(s, alpha):
    """Split-conformal upper quantile: ceil((n+1)(1-alpha))-th smallest score; +inf if not attainable."""
    s = np.sort(np.asarray(s))
    n = len(s)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return np.inf if k > n else s[k - 1]


def conf_quantile_lo(s, alpha):
    s = np.sort(np.asarray(s))
    n = len(s)
    k = int(np.floor((n + 1) * alpha))
    return -np.inf if k < 1 else s[k - 1]


def crc_lambda(s, ypred, ytrue, allow, alpha, grid):
    """Conformal risk control for loss L(lam) = 1{ypred*e^lam <= allow and ytrue > allow} (non-increasing in lam).
    Smallest lam with (n R_hat(lam) + B)/(n+1) <= alpha, B = 1."""
    n = len(s)
    fail = ytrue > allow
    for lam in grid:
        risk = np.sum((ypred * np.exp(lam) <= allow) & fail)
        if (risk + 1.0) / (n + 1.0) <= alpha:
            return lam
    return np.inf


def decide(ypred, q_hi, q_lo, allow):
    up = ypred * np.exp(q_hi)
    lo = ypred * np.exp(q_lo)
    dec = np.full(len(ypred), "defer", dtype=object)
    dec[up <= allow] = "pass"
    dec[lo > allow] = "fail"
    return dec


def metrics(dec, ytrue, allow):
    fail = ytrue > allow
    n = len(ytrue)
    return {
        "n": int(n),
        "automation": float(np.mean(dec != "defer")),
        "cert_pass": float(np.mean(dec == "pass")),
        "cert_fail": float(np.mean(dec == "fail")),
        "false_safe": float(np.mean((dec == "pass") & fail)),
        "false_safe_given_fail": float(np.sum((dec == "pass") & fail) / max(fail.sum(), 1)),
        "fail_given_pass_num": float(np.sum((dec == "pass") & fail)), "pass_num": float(np.sum(dec == "pass")),
        "false_fail": float(np.mean((dec == "fail") & ~fail)),
        "true_fail_rate": float(np.mean(fail)),
    }


# ----------------------------------------------------------------------------------------------------------
def kt_classes(desc, edges):
    return np.digitize(desc, edges)          # 0,1,2 for tertiles


def class_keys(df, scheme):
    if scheme == "marginal":
        return np.zeros(len(df), int)
    if scheme == "lc":
        return df["lc"].map({l: i for i, l in enumerate(LC)}).values
    if scheme == "lc_kt":
        return df["lc"].map({l: i for i, l in enumerate(LC)}).values * 3 + df["ktc"].values
    raise ValueError(scheme)


def fit_rule(cal, scheme, rule, alpha, allow, grid):
    keys = class_keys(cal, scheme)
    out = {}
    for k in np.unique(keys):
        c = cal[keys == k]
        s = c["s"].values
        q_lo = conf_quantile_lo(s, alpha)
        if rule == "cp":
            q_hi = conf_quantile(s, alpha)
        elif rule == "lab":
            # outcome(label)-conditional certification: P(pass | y > S) <= alpha and P(fail | y <= S) <= alpha
            ly = np.log(c["y_pred"].values); f = c["y_true"].values > allow
            t_pass = conf_quantile_lo(ly[f], alpha)            # pass if log yhat < t_pass
            t_fail = conf_quantile(ly[~f], alpha)              # fail if log yhat > t_fail
            q_hi = np.log(allow) - t_pass + 1e-12 if np.isfinite(t_pass) else np.inf
            q_lo = np.log(allow) - t_fail if np.isfinite(t_fail) else -np.inf
        else:
            q_hi = crc_lambda(s, c["y_pred"].values, c["y_true"].values, allow, alpha, grid)
        out[int(k)] = (q_hi, q_lo, len(s))
    return out


def apply_rule(test, scheme, fitted):
    keys = class_keys(test, scheme)
    q_hi = np.array([fitted.get(int(k), (np.inf, -np.inf, 0))[0] for k in keys])
    q_lo = np.array([fitted.get(int(k), (np.inf, -np.inf, 0))[1] for k in keys])
    return q_hi, q_lo


def evaluate(test, scheme, fitted, allow):
    q_hi, q_lo = apply_rule(test, scheme, fitted)
    yp = test["y_pred"].values
    dec = np.full(len(test), "defer", dtype=object)
    dec[yp * np.exp(q_hi) <= allow] = "pass"
    dec[yp * np.exp(q_lo) > allow] = "fail"
    m = metrics(dec, test["y_true"].values, allow)
    # class-conditional false-safe (worst class) on the load-case x Kt-class partition
    kk = class_keys(test, "lc_kt")
    fs = []
    for k in np.unique(kk):
        sel = kk == k
        fsk = np.mean((dec[sel] == "pass") & (test["y_true"].values[sel] > allow))
        m["fscls_%s" % k] = float(fsk)                                   # per-class false-safe, averaged later over resplits
        m["covcls_%s" % k] = float(np.mean(test["s"].values[sel] <= q_hi[sel]))  # per-class upper coverage
        if sel.sum() >= 20:
            fs.append(fsk)
    m["worst_class_false_safe"] = float(np.max(fs)) if fs else float("nan")
    m["coverage_upper"] = float(np.mean(test["s"].values <= q_hi))
    return m, dec


def summarize(rows):
    df = pd.DataFrame(rows)
    num = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and c not in ("seed", "rep")]
    grp = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    agg = df.groupby(grp)[num].agg(["mean", lambda x: np.nanpercentile(x, 5), lambda x: np.nanpercentile(x, 95)])
    agg.columns = ["%s_%s" % (a, {"mean": "mean", "<lambda_0>": "p05", "<lambda_1>": "p95"}[b]) for a, b in agg.columns]
    return agg.reset_index()


def weighted_quantile_conformal(s_cal, w_cal, w_test, alpha):
    """Tibshirani et al. (2019) weighted split conformal upper quantile for one test point."""
    o = np.argsort(s_cal)
    s, w = s_cal[o], w_cal[o]
    p = np.append(w, w_test) / (w.sum() + w_test)
    cum = np.cumsum(p[:-1])
    idx = np.searchsorted(cum, 1 - alpha)
    return np.inf if idx >= len(s) else s[idx]


# ----------------------------------------------------------------------------------------------------------
def load(pred_csv, desc_dj, desc_sj):
    df = pd.read_csv(pred_csv, dtype={"id": str})
    df = df[(df.y_true > 0) & (df.y_pred > 0)].copy()
    df["s"] = np.log(df.y_true) - np.log(df.y_pred)
    ddj = pd.read_csv(desc_dj, dtype={"id": str}); dsj = pd.read_csv(desc_sj, dtype={"id": str})
    # class edges from the training designs only (no calibration or test design enters the taxonomy)
    train = set(json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "raw", "splits.json")))["train"])
    k_src = ddj[ddj.id.isin(train)].drop_duplicates("id")["k99"].astype(float).values
    edges = np.quantile(k_src, [1 / 3, 2 / 3])
    kmap = dict(zip(ddj.id, ddj.k99.astype(float))); kmap.update({("sj", i): v for i, v in zip(dsj.id, dsj.k99.astype(float))})
    kk = np.array([kmap[("sj", i)] if st == "simjeb" else kmap.get(i, np.nan) for i, st in zip(df.id, df.set)])
    df["k99"] = kk
    df["ktc"] = kt_classes(kk, edges)
    return df, edges


SCHEMES = [("cp", "marginal"), ("cp", "lc"), ("cp", "lc_kt"), ("crc", "marginal"), ("crc", "lc"), ("crc", "lc_kt"), ("lab", "marginal"), ("lab", "lc")]
GRID = np.linspace(-0.5, 1.5, 2001)


def exp_exchangeable(df, alphas, allows, R=300, seed=0):
    """Random design-level 50/50 re-splits of the exchangeable pool (cal U test_id)."""
    rng = np.random.default_rng(seed)
    rows = []
    for (model, sd), g in df[df.set.isin(["cal", "test_id"])].groupby(["model", "seed"]):
        ids = np.array(sorted(g.id.unique()))
        for r in range(R):
            perm = rng.permutation(ids); cal_ids = set(perm[: len(ids) // 2])
            cal = g[g.id.isin(cal_ids)]; test = g[~g.id.isin(cal_ids)]
            for a in alphas:
                for A in allows:
                    for rule, scheme in SCHEMES:
                        fit = fit_rule(cal, scheme, rule, a, A, GRID)
                        m, _ = evaluate(test, scheme, fit, A)
                        rows.append(dict(model=model, rule=rule, scheme=scheme, alpha=str(a), allow=str(A), seed=sd, rep=r, **m))
    return rows


def exp_shift(df, alphas, allow, Ns=(0, 10, 20, 40, 80), R=200, seed=1):
    """Source-calibrated rules applied to shifted sets; few-shot recalibration with N target designs."""
    rng = np.random.default_rng(seed)
    rows = []
    for (model, sd), g in df.groupby(["model", "seed"]):
        src = g[g.set.isin(["cal", "test_id"])]
        for tgt_name in ["ood_latent", "ood_performance", "simjeb"]:
            tgt = g[g.set == tgt_name]
            if len(tgt) == 0: continue
            tids = np.array(sorted(tgt.id.unique()))
            for a in alphas:
                for rule, scheme in [("cp", "lc"), ("cp", "lc_kt"), ("crc", "lc"), ("crc", "lc_kt"), ("lab", "lc")]:
                    for N in Ns:
                        if N > 0 and (scheme == "lc_kt" or N >= len(tids)):
                            continue
                        reps = 1 if N == 0 else R
                        for r in range(reps):
                            if N == 0:
                                cal, test = src, tgt
                            else:
                                pick = set(rng.choice(tids, size=N, replace=False))
                                cal = tgt[tgt.id.isin(pick)]; test = tgt[~tgt.id.isin(pick)]
                            fit = fit_rule(cal, scheme, rule, a, allow, GRID)
                            m, _ = evaluate(test, scheme, fit, allow)
                            rows.append(dict(model=model, rule=rule, scheme=scheme, alpha=str(a), allow=str(allow), target=tgt_name,
                                             N=str(N), seed=sd, rep=r, **m))
    return rows


def exp_weighted(df, alphas, allow):
    """Weighted split conformal (covariate-shift correction) per load case, domain classifier on geometry descriptors."""
    from sklearn.linear_model import LogisticRegression
    rows = []
    feats = ["k99", "log_ypred"]
    for (model, sd), g in df.groupby(["model", "seed"]):
        g = g.copy(); g["log_ypred"] = np.log(g.y_pred)
        src = g[g.set.isin(["cal", "test_id"])]
        for tgt_name in ["ood_latent", "ood_performance", "simjeb"]:
            tgt = g[g.set == tgt_name]
            if len(tgt) == 0: continue
            for lc in LC:
                s_c = src[src.lc == lc]; t_c = tgt[tgt.lc == lc]
                X = np.vstack([s_c[feats].values, t_c[feats].values]); y = np.r_[np.zeros(len(s_c)), np.ones(len(t_c))]
                mu, sdv = X.mean(0), X.std(0) + 1e-9
                clf = LogisticRegression(max_iter=1000).fit((X - mu) / sdv, y)
                def w(Z):
                    p = clf.predict_proba((Z - mu) / sdv)[:, 1]; p = np.clip(p, 1e-4, 1 - 1e-4)
                    return p / (1 - p) * (len(s_c) / len(t_c))
                wc = w(s_c[feats].values); wt = w(t_c[feats].values)
                for a in alphas:
                    q = np.array([weighted_quantile_conformal(s_c.s.values, wc, wti, a) for wti in wt])
                    q_lo = conf_quantile_lo(s_c.s.values, a)
                    yp = t_c.y_pred.values; yt = t_c.y_true.values
                    dec = np.full(len(t_c), "defer", dtype=object)
                    dec[yp * np.exp(q) <= allow] = "pass"; dec[yp * np.exp(q_lo) > allow] = "fail"
                    m = metrics(dec, yt, allow); m["coverage_upper"] = float(np.mean(t_c.s.values <= q))
                    rows.append(dict(model=model, alpha=str(a), allow=str(allow), target=tgt_name, lc=lc, seed=sd, **m))
    return rows


def gamma_table(df, alphas):
    rows = []
    for (model, sd), g in df[df.set.isin(["cal", "test_id"])].groupby(["model", "seed"]):
        for a in alphas:
            for lc in LC:
                for kc in [0, 1, 2, None]:
                    c = g[(g.lc == lc) & ((g.ktc == kc) if kc is not None else True)]
                    q = conf_quantile(c.s.values, a)
                    rows.append(dict(model=model, seed=sd, alpha=a, lc=lc, ktc=-1 if kc is None else kc, n=len(c), gamma=float(np.exp(q))))
    return rows


if __name__ == "__main__":
    import sys
    base = sys.argv[1]
    out = os.path.join(base, "results"); os.makedirs(out, exist_ok=True)
    df, edges = load(os.path.join(base, "predictions.csv"), os.path.join(base, "desc_deepjeb.csv"), os.path.join(base, "desc_simjeb.csv"))
    json.dump({"kt_edges_k99": list(map(float, edges))}, open(os.path.join(out, "kt_edges.json"), "w"))
    # accuracy table
    acc = []
    for (model, st, lc), g in df.groupby(["model", "set", "lc"]):
        e = g.y_pred / g.y_true - 1
        acc.append(dict(model=model, set=st, lc=lc, n=len(g), mape=float(np.mean(np.abs(e))), bias=float(np.mean(e)),
                        r2_log=float(1 - np.sum(g.s ** 2) / np.sum((np.log(g.y_true) - np.log(g.y_true).mean()) ** 2))))
    pd.DataFrame(acc).to_csv(os.path.join(out, "accuracy.csv"), index=False)
    pd.DataFrame(gamma_table(df, [0.01, 0.05, 0.10])).to_csv(os.path.join(out, "gamma.csv"), index=False)
    R = int(os.environ.get("R", "300"))
    ALLOW = [float(a) for a in os.environ.get("ALLOW", "700,880,1000,1200").split(",")]
    ASH = float(os.environ.get("ALLOW_SHIFT", "880"))
    ex = exp_exchangeable(df, [0.01, 0.02, 0.05, 0.10], ALLOW, R=R)
    pd.DataFrame(ex).to_csv(os.path.join(out, "exchangeable_raw.csv"), index=False)
    summarize(ex).to_csv(os.path.join(out, "exchangeable_summary.csv"), index=False)
    sh = exp_shift(df, [0.05], ASH, R=int(os.environ.get("RS", "200")))
    pd.DataFrame(sh).to_csv(os.path.join(out, "shift_raw.csv"), index=False)
    summarize(sh).to_csv(os.path.join(out, "shift_summary.csv"), index=False)
    wt = exp_weighted(df, [0.05], ASH)
    pd.DataFrame(wt).to_csv(os.path.join(out, "weighted.csv"), index=False)
    print("done")
