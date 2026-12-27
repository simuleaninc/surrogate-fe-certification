"""Design-level label-conditional rule with labels multiplied by the mesh factor for the pass threshold (the fail threshold keeps the dataset labels), and check-level pass shares with the factor product."""
import sys, json, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,'..')
import numpy as np, pandas as pd
from conf6 import passed_after
t=pd.read_csv('v6_table.csv'); t=t[t['sample']==1]; G={l:float((t[t.lc==l].far_L2/t[t.lc==l].far_L0).max()) for l in ('VER','HOR','DIA','TOR')}
LC=['ver','hor','dia','tor']; d=pd.read_csv('../far6/predictions.csv',dtype={'id':str}); d=d[(d.model=='pointnet')&d.set.isin(['cal','test_id'])]; g=np.array([G[l.upper()] for l in LC]); out={'G':G}
for S in (250.,350.,450.,587.):
    a,b,_=passed_after(G,S); out['pass_%d'%S]=[a,b]
    for tag,f in (('plain',np.ones(4)),('mesh',g)):
        R=[]
        for s,h in d.groupby('seed'):
            Y=h.pivot(index='id',columns='lc',values='y_true')[LC].values*f; P=h.pivot(index='id',columns='lc',values='y_pred')[LC].values; M=np.log(P/S).max(axis=1); F=(Y>S).any(axis=1); F0=(Y/f>S).any(axis=1); n=len(M)
            for r in range(300):
                p=np.random.default_rng([7,r]).permutation(n); c,e=p[:n//2],p[n//2:]; x=np.sort(M[c][F[c]]); z=np.sort(M[c][~F0[c]]); k=int(np.floor((len(x)+1)*.05)); q=int(np.ceil((len(z)+1)*.95))
                tp=x[k-1] if k>=1 else -np.inf; tf=z[q-1] if q<=len(z) else np.inf
                fa=M[e]>tf; pa=(M[e]<tp)&~fa; R.append([pa.mean(),fa.mean(),pa[F[e]].mean(),F[e].mean()])
        R=np.mean(R,0); out['%s_%d'%(tag,S)]=dict(cpass=R[0],cfail=R[1],fp=R[2],failing=R[3],fe=248+1000*(1-R[0]-R[1]),fe_passonly=248+1000*(1-R[0]))
json.dump(out,open('mesh_rule.json','w'),indent=1)
for k,v in out.items(): print(k, {a:round(b,3) for a,b in v.items()} if isinstance(v,dict) else np.round(v,3))
