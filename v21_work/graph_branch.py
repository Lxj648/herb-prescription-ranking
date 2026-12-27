"""Trainable relational graph attention set encoder, full-catalog utility prediction."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import time,argparse
from pathlib import Path
from common import *
from scipy.special import softmax
from scipy.sparse import csr_matrix
from collections import Counter
S,H=390,805
OUT=Path(__file__).resolve().parent
def scale(x):return x/np.maximum(x.max(1,keepdims=True),1e-9)
def sparse(a,top=32):
 a=a.copy();ix=np.argpartition(a,-top,axis=1)[:,-top:];b=np.zeros_like(a);np.put_along_axis(b,ix,np.take_along_axis(a,ix,1),1)
 return csr_matrix(b/np.maximum(b.sum(1,keepdims=True),1e-8))
def data(tr,ids):
 hist=defaultdict(set)
 for u in tr: hist[f[u]].add(y[u])
 p=list(hist);q=list(dict.fromkeys(f[u] for u in ids));pm={t:i for i,t in enumerate(p)};qm={t:i for i,t in enumerate(q)}
 cases=[(i,r) for i,t in enumerate(p) for r in sorted(hist[t])]
 freq=Counter(r for i,r in cases);w=np.array([freq[r]**-.4 for i,r in cases],np.float32); inv=np.array([i for i,r in cases])
 Y=hot([r for i,r in cases],H);z=Y*2/(5+Y.sum(1,keepdims=True));X=hot(p,S);Q=hot(q,S)
 mass=np.bincount(inv,weights=w,minlength=len(p)).astype(np.float32);sums=np.zeros((len(p),H),np.float32);np.add.at(sums,inv,z*w[:,None])
 a=norm(X[inv]);b=norm(Y);ss=a.T@(a*w[:,None]);hh=b.T@(b*w[:,None]);sh=a.T@(b*w[:,None]);np.fill_diagonal(ss,0);np.fill_diagonal(hh,0)
 A=sparse(np.block([[ss,np.zeros_like(sh)],[np.zeros_like(sh.T),hh]]));B=sparse(np.block([[np.zeros_like(ss),sh],[sh.T,np.zeros_like(hh)]]))
 exact=np.zeros((len(q),H),np.float32);cnt=np.zeros(len(q),np.float32)
 for i,t in enumerate(q):
  if t in pm: exact[i]=sums[pm[t]];cnt[i]=mass[pm[t]]
 return X,Q,sums/mass[:,None],mass,A,B,exact,cnt,np.array([qm[f[u]] for u in ids])
def fit(X,Q,Z,mass,A,B,seed,mode,epochs):
 rng=np.random.default_rng(seed);d=48;heads=3
 raw=np.concatenate([np.load(DATA/'features/symptom_bge.npz')['vectors'],np.load(DATA/'features/herb_bge.npz')['vectors']]).astype(np.float32)
 raw=norm(raw-raw.mean(0));u,s,_=np.linalg.svd(raw,full_matrices=False);E=norm(u[:,:d]*s[:d]**.6)*3
 def r(a,b,scale=1):return (rng.standard_normal((a,b))*scale/np.sqrt(a)).astype(np.float32)
 # E is trainable, same/cross-type message projections and attention weights are learned.
 P=[E.astype(np.float32),r(d,d,.4),r(d,d,.4),r(d,heads,.2),r(d*(heads+1),d),r(d,d),np.zeros(H,np.float32)]
 P0=E.copy()
 mm=[np.zeros_like(v) for v in P];vv=[np.zeros_like(v) for v in P]
 prior=(Z*mass[:,None]).sum(0)/mass.sum(); bias=np.log(prior+1e-6)
 weight=mass**(.83 if mode==0 else .60);weight/=weight.mean()
 def forward(x):
  E,U,V,G,W,T,c=P
  AE=A@E;BE=B@E;N=np.tanh(E+AE@U+BE@V);sn=N[:S];hn=np.tanh(N[S:]@T)
  logits=sn@G;g=np.exp(logits-logits.max(0));N0=x.sum(1,keepdims=True)
  pools=[x@sn/N0];att=[]
  for j in range(heads):
   a=x*g[:,j];a/=a.sum(1,keepdims=True);att.append(a);pools.append(a@sn)
  feat=np.concatenate(pools,1);q=np.tanh(feat@W)
  return q,hn,(AE,BE,N,sn,g,N0,att,pools,feat)
 step=0;pred=[];emb=[]
 for ep in range(epochs):
  for ix in np.array_split(rng.permutation(len(X)),max(1,len(X)//192)):
   x=X[ix];z=Z[ix];w=weight[ix,None]
   E,U,V,G,W,T,c=P
   q,h,(AE,BE,N,sn,g,n,att,pools,feat)=forward(x)
   dropout=(rng.random(q.shape)>.12).astype(np.float32)/.88;qd=q*dropout
   fac=3/np.sqrt(d);l=fac*qd@h.T+bias+c;prob=softmax(l,axis=1)
   err=(prob*z.sum(1,keepdims=True)-z)*w/len(ix)
   dq=fac*(err@h)*dropout*(1-q*q);dh=fac*(err.T@qd)*(1-h*h)
   df=dq@W.T;ds=x.T@(df[:,:d]/n);dg=np.zeros((S,heads),np.float32)
   for j,a in enumerate(att):
    dp=df[:,(j+1)*d:(j+2)*d];ds+=a.T@dp
    gscore=(a*(dp@sn.T-(dp*pools[j+1]).sum(1,keepdims=True))).sum(0)
    dg[:,j]=gscore;ds+=gscore[:,None]*G[:,j]
   dN=np.concatenate([ds,dh@T.T])*(1-N*N)
   grads=[dN+A.T@(dN@U.T)+B.T@(dN@V.T)+.0001*(E-P0),AE.T@dN+.0004*U,BE.T@dN+.0004*V,sn.T@dg+.0004*G,feat.T@dq+.0004*W,N[S:].T@dh+.0004*T,err.sum(0)+.0001*c]
   step+=1
   for j,g0 in enumerate(grads):
    mm[j]=.9*mm[j]+.1*g0;vv[j]=.999*vv[j]+.001*g0*g0
    P[j]-=(.004 if ep<epochs*.7 else .002)*(mm[j]/(1-.9**step))/(np.sqrt(vv[j]/(1-.999**step))+1e-7)
  if ep in [epochs//2,epochs*3//4,epochs-1]:
   q,h,_=forward(Q);l=softmax(3/np.sqrt(d)*q@h.T+bias+P[-1],axis=1);pred.append(l)
   tr,_,_=forward(X);emb.append((norm(tr),norm(q)))
 return np.mean(pred,0)*np.average(Z.sum(1),weights=mass),emb[-1]
 # P0 is immutable initial semantic embedding (assigned below).
def run(k,epochs=36,training_ids=None,query_ids=None):
 training_ids=src[k] if training_ids is None else training_ids
 query_ids=queries[k] if query_ids is None else query_ids
 X,Q,Z,mass,A,B,exact,cnt,rev=data(training_ids,query_ids);out={}
 scores=[];retr=[]
 for seed,mode in [(2020,0),(2021,1)]:
  st=time.time();p,(L,R)=fit(X,Q,Z,mass,A,B,seed,mode,epochs)
  # Learned graph-set latent retrieval with independent raw symptom cosine.
  sim=np.maximum(R@L.T,0)*.65+np.maximum(norm(Q)@norm(X).T,0)*.35
  top=np.argpartition(-sim,min(79,len(X)-1),axis=1)[:,:80];v=np.take_along_axis(sim,top,1)
  w=v**10*np.sqrt(mass[top]).clip(1,8)
  rr=np.einsum('nk,nkh->nh',w,Z[top])/(w.sum(1,keepdims=True)+1e-8)
  scores.append(p);retr.append(rr)
  print(k,seed,round(time.time()-st,1),flush=True)
 p=np.mean(scores,axis=0);r=np.mean(retr,axis=0);mix=.5*p+.5*r
 for name,a in [('gnn',p),('retr',r),('mix',mix),('post',(exact+35*mix)/(cnt[:,None]+35)),('gnnpost',(exact+35*p)/(cnt[:,None]+35))]:out[name]=scale(a)[rev]
 np.savez(OUT/f'gnn_{k}.npz',ids=query_ids,**out)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--keys',nargs='+',default=KEYS);a.add_argument('--epochs',type=int,default=36);c=a.parse_args()
 for k in c.keys:run(k,c.epochs)
