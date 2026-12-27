"""Target covariate weighting and local shrinkage; no target labels."""
from robust import *
def runp(k,tr,ids):
 p,q,X,Q,Y,Z,inv,w,rev=extract(tr,ids)
 pm={x:i for i,x in enumerate(p)};nq=np.bincount(rev,minlength=len(q)).astype(np.float32)
 c=Counter(f[u] for u in tr);tc=np.array([c[x] for x in p],np.float32)
 # Estimate target density ratio at exact syndrome and semantic neighbourhood level.
 Xi=norm(X);Qi=norm(Q);K=Xi@Xi.T;L=Qi@Xi.T
 B=np.load(DATA/'features/symptom_bge.npz')['vectors'].astype(np.float32);B=norm(B-B.mean(0))
 Xs=norm(X@B);Qs=norm(Q@B);KK=.7*K**4+.3*np.maximum(Xs@Xs.T,0)**8;LL=.7*L**4+.3*np.maximum(Qs@Xs.T,0)**8
 srcdensity=KK@tc;tgtdensity=LL.T@nq*len(tr)/len(ids)
 ratio=(tgtdensity+30)/(srcdensity+30);ratio=ratio.clip(.25,4)
 Qratio=((.7*(Qi@Qi.T)**4+.3*np.maximum(Qs@Qs.T,0)**8)@nq*len(tr)/len(ids)+30)/(LL@tc+30)
 out={}
 for power in [.45,.85]:
  ww=w*ratio[inv]**power;mass=np.bincount(inv,weights=ww,minlength=len(p)).astype(np.float32);Sums=np.zeros((len(p),H),np.float32);np.add.at(Sums,inv,Z*ww[:,None])
  prior=Sums.sum(0)/mass.sum();prof=(X.T@Sums+25*prior)/(X.T@mass+25)[:,None]
  lift=prior*np.exp(Q@np.log((prof+1e-6)/(prior+1e-6))/Q.sum(1,keepdims=True)**.65);lift[Q.sum(1)==1]=(Q@prof)[Q.sum(1)==1]
  A=.72*K+.18*K**3+.10*Xs@Xs.T;A.flat[::len(A)+1]+=7/mass
  coef=cho_solve(cho_factor(A,overwrite_a=True,check_finite=False),Sums/mass[:,None]-prior,check_finite=False)
  gp=np.maximum(prior+(.72*L+.18*L**3+.10*Qs@Xs.T)@coef,0)
  # On target-heavy low-support symptoms, shrink more strongly to pooled neighbours.
  ker=.8*L**6+.2*np.maximum(Qs@Xs.T,0)**8
  tau=15*np.clip(Qratio,.5,3)**.5
  est=(ker@Sums+tau[:,None]*lift)/(ker@mass[:,None]+tau[:,None])
  out['prop'+str(power)]=scaled(.55*gp+.45*est)[rev]
 np.savez(OUT/f'prop_{k}.npz',ids=ids,**out);print(k,flush=True)
if __name__=='__main__':
 spl=json.load(open(OUT/'splits.json'));a=argparse.ArgumentParser();a.add_argument('--keys',nargs='+',default=list(spl)+KEYS);args=a.parse_args()
 for k in args.keys:
  if k in spl:runp(k,spl[k]['train'],spl[k]['valid'])
  else:runp(k,src[k],queries[k])
