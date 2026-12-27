"""Numbers of Section 3.1 and Table 4 from v6_table.csv, growth_v6.csv and kink_v6.json."""
import json, sys, numpy as np, pandas as pd
from scipy.optimize import brentq
from conf6 import passed_after   # pass counts of the product factor
t = pd.read_csv('v6_table.csv'); k = pd.DataFrame(json.load(open('kink_v6.json'))); g = pd.read_csv('growth_v6.csv')
m = t.merge(k, on=['design', 'lc']).merge(g.drop(columns='at_L2').assign(at_L2=g.at_L2), on=['design', 'lc'])
m['raw'] = m.raw_L1 / m.raw_L0; m['r1'] = m.far_L1 / m.far_L0; m['r2'] = m.far_L2 / m.far_L0; m['g'] = 100 * (m.at_L2 / m.at_L1 - 1)
m['dr'] = 100 * (m.raw_L0 / m.label_raw - 1).abs(); m['df'] = 100 * (m.far_L0 / m.label_far - 1).abs()
def growth(a): w = np.radians(180 + a); return 100 * (2 ** (1 - brentq(lambda l: np.sin(l * w) + l * np.sin(w), .4, .99999)) - 1) if a > .5 else 0
s = m[m['sample'] == 1]; n = s.design.nunique(); N = len(s); c = s['kink0.4'] > 10
q = dict(n=n, N=N, dr=m.dr.max(), df=m['df'].max(), rmin=s.raw.min(), rmax=s.raw.max(), rmed=s.raw.median(), med1=100 * (s.r1.median() - 1), med2=100 * (s.r2.median() - 1), mx1=s.r1.max(), mx2=s.r2.max(),
         nc=int(c.sum()), dc=s[c].design.nunique(), mc=s.g[c].median(), ms=s.g[~c].median(), xs=s.g[~c].max(), amax=s['kink0.4'].max(), refined=bool(s.in_refined.all()), iface=int(s.on_interface.sum()), g_down=int((s.far_L2 < s.far_L1).sum()))
for S in (250, 350, 450, 587):
    ok = s.far_L0 <= S; q['met%d' % S] = int(ok.sum()); q['exc%d' % S] = int((ok & (s.far_L2 > S)).sum())
G = {l: s[s.lc == l].r2.max() for l in ('VER', 'HOR', 'DIA', 'TOR')}; q.update({'gfe_' + l: v for l, v in G.items()})
q['level'] = 100 / (n + 1); print({a: (round(b, 3) if isinstance(b, float) else b) for a, b in q.items()})
v = s[c][['design', 'lc', 'kink0.4', 'g', 'far_L2']].copy(); v['theory'] = v['kink0.4'].map(growth); print(v.round(1).to_string())
x = m[m.design == '10_30']; print(x[['lc', 'raw', 'r1', 'r2', 'kink0.4', 'g', 'raw_L0', 'raw_L1', 'far_L0', 'far_L1', 'far_L2', 'at_L0', 'at_L1', 'at_L2']].round(2).to_string())
print('largest ratios'); print(s.sort_values('r2').tail(8)[['design', 'lc', 'r1', 'r2', 'kink0.4', 'g', 'far_L0', 'far_L2', 'in_refined']].round(2).to_string())
json.dump({a: (float(b) if not isinstance(b, bool) else b) for a, b in q.items()}, open('fe_numbers.json', 'w'), indent=1); m.to_csv('fe_merged.csv', index=False)
