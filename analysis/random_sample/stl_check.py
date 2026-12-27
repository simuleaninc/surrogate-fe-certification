"""Is the kink at the h/4 peak already present in the distributed surface (STL) of the design?"""
import sys, json, numpy as np; sys.path.insert(0,'../../fe/random_sample')
from scipy.spatial import cKDTree
import crease_kink as C
SD='../../data/deepjeb/SurfaceMesh/'   # from SurfaceMesh.tar.gz of DeepJEB
def stl(f):
    b=open(f,'rb').read(); 
    if b[:5]==b'solid' and b'facet' in b[:400]:
        import re; v=np.array([l.split()[1:4] for l in b.decode().split('\n') if l.strip().startswith('vertex')],float); return v.reshape(-1,3,3)
    n=np.frombuffer(b[80:84],'<u4')[0]; a=np.frombuffer(b[84:84+50*n],dtype=[('n','<f4',3),('v','<f4',(3,3)),('a','<u2')]); return a['v'].astype(float)
for d in sys.argv[1:]:
    V=stl(SD+d+'.stl'); ex=V.max((0,1))-V.min((0,1)); L=np.linalg.norm(V-np.roll(V,1,1),axis=2)
    pk=json.load(open('abaqus_results/peak_%s_L2.json'%d)); S=C.surface('../../data/deepjeb/decks/SolverDeck/%s.fem'%d)
    print(d,'tris',len(V),'extent',ex.round(1),'FE extent',np.ptp(S[0],axis=0).round(1),'median STL edge %.2f'%np.median(L), 'min',V.min((0,1)).round(1),S[0].min(0).round(1))
    pts,inv=np.unique(V.reshape(-1,3).round(5),axis=0,return_inverse=True); T=inv.reshape(-1,3); N=np.cross(V[:,1]-V[:,0],V[:,2]-V[:,0]); A=np.linalg.norm(N,axis=1); N/=np.maximum(A,1e-15)[:,None]
    ctr=V.mean(1); tr=cKDTree(ctr)
    for l in ('VER','HOR','DIA','TOR'):
        x=np.array(pk[l]['peak_xyz']); res=[]
        for R in (0.4,1.0):
            q=tr.query_ball_point(x,R+1.0); E={}
            for t in q:
                if A[t]<1e-9: continue
                for i in range(3): E.setdefault(tuple(sorted((T[t,i],T[t,(i+1)%3]))),[]).append(t)
            best=0;tot=0
            for (i,j),ts in E.items():
                if len(ts)!=2: continue
                m=(pts[i]+pts[j])/2; 
                if np.linalg.norm(m-x)>R: continue
                an=np.degrees(np.arccos(np.clip(N[ts[0]]@N[ts[1]],-1,1)))
                if N[ts[0]]@(ctr[ts[1]]-ctr[ts[0]])>0 and an>best: best=an
            # turn of the surface normal across +-R on the surface
            w=[t for t in tr.query_ball_point(x,R) if A[t]>1e-9]; mx=np.degrees(np.arccos(np.clip((N[w]@N[w].T).min(),-1,1))) if w else 0
            res.append((round(best,1),round(mx,1),len(w)))
        dist=np.linalg.norm(pts-x,axis=1).min(); print('  %s dist %.3f  FE kink %.1f | STL (max concave edge, max normal turn, n) r0.4 %s r1.0 %s'%(l,dist,C.kink(S,x,.4)[0],*res))
