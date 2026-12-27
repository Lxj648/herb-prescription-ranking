"""Prescription-level latent mixture: learn herb topics from individual formulas, then infer from symptoms."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import sys,time,argparse
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'v19_work'))
from common import *
from scipy.special import softmax
from scipy.sparse import csr_matrix
from collections import Counter
S,H=390,805
OUT=Path(__file__).resolve().parent
def normmax(a):return a/np.maximum(a.max(1,keepdims=True),1e-9)
def run(k):
 tr=src[k];ids=queries[k];rng=np.random.default_rng(202012)
 hist=defaultdict(set)
 for u in tr:hist[f[u]].add(y[u])
 pats=list(hist);qs=list(dict.fromkeys(f[u] for u in ids));qmap={p:i for i,p in enumerate(qs)};pmap={p:i for i,p in enumerate(pats)}
 cases=[(i,r) for i,p in enumerate(pats) for r in sorted(hist[p])]
 cnt=Counter(r for i,r in cases);w=np.array([cnt[r]**-.4 for i,r in cases],np.float32)
 inv=np.array([i for i,r in cases]);X=hot(pats,S);Q=hot(qs,S);Y=hot([r for i,r in cases],H);Y*=2/(5+Y.sum(1,keepdims=True)); total=Y.sum(1)
 # KL-NMF of per-prescription, not per-syndrome averages. Topic-word and topic-case simplex.
 # Sparse E-step computes responsibilities only for observed herb labels.
 rows,cols=Y.nonzero();obs=Y[rows,cols]*w[rows];K=64
 V=rng.gamma(1.1,1,(K,H)).astype(np.float32);V/=V.sum(1,keepdims=True)
 U=rng.gamma(1.1,1,(len(Y),K)).astype(np.float32);U/=U.sum(1,keepdims=True)
 for ep in range(30):
  # Block EM to bound peak memory.
  A=np.zeros_like(U);B=np.zeros_like(V)
  for ix in np.array_split(np.arange(len(rows)),max(1,len(rows)//18000)):
   rr=rows[ix];cc=cols[ix];r=U[rr]*V[:,cc].T;r*=obs[ix,None]/np.maximum(r.sum(1,keepdims=True),1e-10)
   np.add.at(A,rr,r);np.add.at(B.T,cc,r)
  U=(A+.0008);U/=U.sum(1,keepdims=True)
  V=(B+.003);V/=V.sum(1,keepdims=True)
 # Utility mass and topics per case, aggregated by syndrome.
 mass=np.bincount(inv,weights=w,minlength=len(pats)).astype(np.float32)
 z=np.zeros((len(pats),H),np.float32);np.add.at(z,inv,Y*w[:,None]);z/=mass[:,None]
 t=np.zeros((len(pats),K),np.float32);np.add.at(t,inv,U*(w*total)[:,None]);t/=mass[:,None]
 # Retain a direct full-catalog residual and train both the residual and mixture head.
 prior=(z*mass[:,None]).sum(0)/mass.sum();profile=(X.T@(z*mass[:,None])+20*prior)/(X.T@mass+20)[:,None]
 a=np.sqrt(profile);a-=a.mean(0);u,s,_=np.linalg.svd(a,full_matrices=False);g=norm(u[:,:64]*s[:64]**.5)
 raw=np.load(DATA/'features/symptom_bge.npz')['vectors'];u,s,_=np.linalg.svd(raw-raw.mean(0),full_matrices=False);g2=norm(u[:,:64]*s[:64]**.5)
 def make(X):
  n=X.sum(1,keepdims=True)
  return np.concatenate([norm(X)*2,norm(X@g)*2,norm(X@g2),np.log1p(n)*.2],1).astype(np.float32)
 X0,Q0=make(X),make(Q)
 d=96
 def r(a,b):return (rng.standard_normal((a,b))/np.sqrt(a)).astype(np.float32)
 P=[r(X0.shape[1],d),r(d,K),r(d,H)*.1,np.zeros(K,np.float32),np.log(prior+1e-6).astype(np.float32)]
 m=[np.zeros_like(p) for p in P];v=[np.zeros_like(p) for p in P]
 ptopic=(t*mass[:,None]).sum(0);ptopic/=ptopic.sum()
 w0=mass**.75;w0/=w0.mean();step=0;ps=[];ts=[]
 for ep in range(45):
  for ix in np.array_split(rng.permutation(len(X0)),max(1,len(X0)//192)):
   A,B,C,b,c=P;x=X0[ix];h=np.tanh(x@A);d0=(rng.random(h.shape)>.15).astype(np.float32)/.85;h0=h*d0
   q=softmax(h0@B+b+np.log(ptopic+1e-6),axis=1);p=softmax(h0@C+c,axis=1)
   mix=.45*(q@V)+.55*p;target=z[ix];e=-target/np.maximum(mix,1e-9)*w0[ix,None]/len(ix)
   dq=.45*(e@V.T);dp=.55*e
   dq=q*(dq-(q*dq).sum(1,keepdims=True))+.5*(q*t[ix].sum(1,keepdims=True)-t[ix])*w0[ix,None]/len(ix)
   dp=p*(dp-(p*dp).sum(1,keepdims=True))
   dh=(dq@B.T+dp@C.T)*d0*(1-h*h)
   gs=[x.T@dh+.0004*A,h0.T@dq+.0004*B,h0.T@dp+.0004*C,dq.sum(0),dp.sum(0)]
   step+=1
   for j,g0 in enumerate(gs):
    m[j]=.9*m[j]+.1*g0;v[j]=.999*v[j]+.001*g0*g0;P[j]-=.003*(m[j]/(1-.9**step))/(np.sqrt(v[j]/(1-.999**step))+1e-7)
  if ep in [24,34,44]:
   h=np.tanh(Q0@P[0]);q=softmax(h@P[1]+P[3]+np.log(ptopic+1e-6),axis=1);p=softmax(h@P[2]+P[4],axis=1)
   ps.append(.45*(q@V)+.55*p);ts.append(q@V)
 p=np.mean(ps,0)*np.average(z.sum(1),weights=mass);t=np.mean(ts,0)*np.average(z.sum(1),weights=mass)
 exact=np.zeros_like(p);n=np.zeros(len(qs),np.float32)
 for i,q in enumerate(qs):
  if q in pmap:n[i]=mass[pmap[q]];exact[i]=z[pmap[q]]*n[i]
 rev=np.array([qmap[f[u]] for u in ids]);res={}
 for n0,a in [('topic',t),('topicmix',p),('topicpost',(exact+35*p)/(n[:,None]+35))]:res[n0]=normmax(a)[rev]
 np.savez(OUT/f'topic_{k}.npz',ids=ids,**res);print(k,'done',flush=True)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--keys',nargs='+',default=KEYS);a=ap.parse_args()
 for k in a.keys:run(k)
