"""Certified passes with the product of the surrogate and mesh factors (network, all 496 exchangeable designs, S = 350 MPa)."""
import json, numpy as np, pandas as pd, sys
sys.path.insert(0, '..')
from conformal_analysis import conf_quantile
LC = ["ver", "hor", "dia", "tor"]
def passed_after(gfe, S=350.0):
    d = pd.read_csv('../far6/predictions.csv', dtype={'id': str}); d = d[(d.model == 'pointnet') & d.set.isin(['cal', 'test_id'])]; a, b, gm = [], [], []
    for s, h in d.groupby('seed'):
        q = {l: np.exp(conf_quantile(np.log(h[h.lc == l].y_true / h[h.lc == l].y_pred).values, .05)) for l in LC}; f = h.lc.map(q)
        a.append(np.mean(h.y_pred * f <= S)); b.append(np.mean(h.y_pred * f * h.lc.map({k.lower(): v for k, v in gfe.items()}) <= S)); gm.append([q[l] for l in LC])
    return float(np.mean(a)), float(np.mean(b)), dict(zip(['VER', 'HOR', 'DIA', 'TOR'], np.mean(gm, 0)))
if __name__ == '__main__': print(passed_after(dict(VER=1.96, HOR=1.50, DIA=1.89, TOR=1.10)))
