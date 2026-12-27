"""Latent prescription-family prior shift: symptom-only target EM, hierarchical expected F1."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import sys,time,argparse,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'v19_work'))
from common import *
from collections import Counter
from scipy.special import softmax
from scipy.linalg import cho_factor,cho_solve
OUT=Path(__file__).resolve().parent
S,H=390,805
def scaled(x):return x/np.maximum(x.max(1,keepdims=True),1e-9)
def extract(tr,ids):
 hist=defaultdict(set)
 for u in tr:hist[f[u]].add(y[u])
 p=list(hist);q=list(dict.fromkeys(f[u] for u in ids));qm={x:i for i,x in enumerate(q)}
 cases=[(i,r) for i,s in enumerate(p) for r in sorted(hist[s])]
 freq=Counter(r for _,r in cases);w=np.array([freq[r]**-.45 for _,r in cases],np.float32)
 inv=np.array([i for i,_ in cases]);x=hot(p,S);Q=hot(q,S)
 Y=hot([r for _,r in cases],H);Z=Y*2/(5+Y.sum(1,keepdims=True));rev=np.array([qm[f[u]] for u in ids])
 return p,q,x,Q,Y,Z,inv,w,rev
def latent(Y,w,K=36):
 rng=np.random.default_rng(2103);rows,cols=Y.nonzero();obs=w[rows]/np.sqrt(Y.sum(1)[rows])
 U=rng.gamma(1.2,1,(len(Y),K)).astype(np.float32);U/=U.sum(1,keepdims=True)
 V=rng.gamma(1.2,1,(K,H)).astype(np.float32);V/=V.sum(1,keepdims=True)
 for ep in range(28):
  a=np.zeros_like(U);b=np.zeros_like(V)
  for ix in np.array_split(np.arange(len(rows)),max(1,len(rows)//24000)):
   rr=rows[ix];cc=cols[ix];r=U[rr]*V[:,cc].T;r*=obs[ix,None]/np.maximum(r.sum(1,keepdims=True),1e-8)
   np.add.at(a,rr,r);np.add.at(b.T,cc,r)
  U=a+.003;U/=U.sum(1,keepdims=True);V=b+.005;V/=V.sum(1,keepdims=True)
 return U,V
def run(k,tr,ids):
 start=time.time();p,q,X,Q,Y,Z,inv,w,rev=extract(tr,ids);U,V=latent(Y,w)
 mass=np.bincount(inv,weights=w,minlength=len(p)).astype(np.float32);sums=np.zeros((len(p),H),np.float32);np.add.at(sums,inv,Z*w[:,None])
 prior=sums.sum(0)/mass.sum();prof=(X.T@sums+25*prior)/(X.T@mass+25)[:,None]
 # Baseline proxy: strong empirical Bayes additive and high-order kernel.
 X0=norm(X);Q0=norm(Q);K=X0@X0.T;L=Q0@X0.T
 a=.75*K+.25*K**3;a.flat[::len(a)+1]+=7/mass
 coef=cho_solve(cho_factor(a,check_finite=False),sums/mass[:,None]-prior,check_finite=False)
 gp=np.maximum(prior+(.75*L+.25*L**3)@coef,0)
 lift=prior*np.exp(Q@np.log((prof+1e-6)/(prior+1e-6))/Q.sum(1,keepdims=True)**.65)
 lift[Q.sum(1)==1]=(Q@prof)[Q.sum(1)==1]
 ker=L**6;back=(ker@sums+20*lift)/(ker@mass[:,None]+20);proxy=.5*gp+.5*back
 # Latent family x symptom likelihood, with exact-pattern empirical Bayes correction.
 R=np.zeros((len(p),U.shape[1]),np.float32);np.add.at(R,inv,U*w[:,None]);c=R.sum(0);pi=c/c.sum()
 pop=(X.T@mass)/mass.sum();sm=(R.T@X+40*pop)/(c[:,None]+40)
 # Per-topic length-conditioned symptom likelihood model. Exact pattern posterior shrunk toward likelihood.
 plen=np.minimum(X.sum(1).astype(int),5)-1;qlen=np.minimum(Q.sum(1).astype(int),5)-1
 PL=np.eye(5,dtype=np.float32)[plen]
 lc=(R.T@PL+15*(mass@PL/mass.sum()))/(c[:,None]+15)
 score=Q@np.log((sm+1e-6)/(pop+1e-6)).T/Q.sum(1,keepdims=True)**.65+np.log(lc[:,qlen].T+1e-6)
 p0=softmax(score+np.log(pi+1e-8),axis=1)
 pmap={s:i for i,s in enumerate(p)}
 for i,s in enumerate(q):
  if s in pmap:
   j=pmap[s];p0[i]=(R[j]+35*p0[i])/(mass[j]+35)
 # Unlabeled target composition estimates, shrunk to training prior.
 freq=np.bincount(rev,minlength=len(q)).astype(np.float32);post={}
 for lam in [.5,2.0]:
  pr=pi.copy()
  for it in range(45):
   pp=p0*(pr/pi)[None,:];pp/=pp.sum(1,keepdims=True)
   pr=(freq@pp+lam*freq.sum()*pi)/((1+lam)*freq.sum())
  pp=p0*(pr/pi)[None,:];pp/=pp.sum(1,keepdims=True);post[lam]=pp
 # Each family learns herb utility; shrink symptom-specific estimates to global profile.
 # No group membership supplied at prediction; use marginal latent posterior.
 models={k:np.zeros_like(proxy) for k in ['latent','shift05','shift2']}
 for j in range(U.shape[1]):
  ww=U[:,j]*w;smass=np.bincount(inv,weights=ww,minlength=len(p)).astype(np.float32)
  ss=np.zeros_like(sums);np.add.at(ss,inv,Z*ww[:,None]);gprior=(ss.sum(0)+20*prior)/(smass.sum()+20)
  profile=(X.T@ss+25*prof)/(X.T@smass+25)[:,None]
  b=gprior*np.exp(Q@np.log((profile+1e-6)/(gprior+1e-6))/Q.sum(1,keepdims=True)**.65)
  b[Q.sum(1)==1]=(Q@profile)[Q.sum(1)==1]
  z=(ker@ss+15*b)/(ker@smass[:,None]+15)
  models['latent']+=p0[:,j,None]*z;models['shift05']+=post[.5][:,j,None]*z;models['shift2']+=post[2.0][:,j,None]*z
 # The absolute shift correction is anchored to strong full-catalog empirical estimate.
 out={'proxy':proxy,'latent':models['latent'],'shift05':models['shift05'],'shift2':models['shift2'],
      'mix':.6*proxy+.4*models['shift05'],'delta':np.maximum(proxy+1.5*(models['shift05']-models['latent']),0)}
 # Add a family-robust cap on high-density label directions: reduce exact duplicate family's influence.
 # Importance of low-density prototype assignments is averaged rather than taking one hard family.
 entropy=-np.sum(U*np.log(U+1e-9),axis=1);w2=w*(.5+.5*entropy/np.log(U.shape[1]))
 # Downweight globally crowded latent families, clipped to avoid unstable inverse weights.
 balance=np.clip((U@(pi/(1/U.shape[1])))**-.35,.5,2)
 w2*=balance;mass2=np.bincount(inv,weights=w2,minlength=len(p)).astype(np.float32);ss=np.zeros_like(sums);np.add.at(ss,inv,Z*w2[:,None])
 pr=ss.sum(0)/mass2.sum();prof2=(X.T@ss+25*pr)/(X.T@mass2+25)[:,None]
 bx=pr*np.exp(Q@np.log((prof2+1e-6)/(pr+1e-6))/Q.sum(1,keepdims=True)**.65);bx[Q.sum(1)==1]=(Q@prof2)[Q.sum(1)==1]
 rob=(ker@ss+20*bx)/(ker@mass2[:,None]+20)
 out['robust']=.5*rob+.5*gp
 np.savez(OUT/f'{k}.npz',ids=ids,**{n:scaled(v)[rev] for n,v in out.items()})
 print(k,'seconds',round(time.time()-start,1),'target mix shift',round(float(np.abs((freq@post[.5])/freq.sum()-pi).sum()),3),flush=True)
if __name__=='__main__':
 spl=json.load(open(OUT/'splits.json'));a=argparse.ArgumentParser();a.add_argument('--keys',nargs='+',default=list(spl)+KEYS);args=a.parse_args()
 for k in args.keys:
  if k in spl:run(k,spl[k]['train'],spl[k]['valid'])
  else:run(k,src[k],queries[k])
