"""Prescription-family bagging: disjoint latent families excluded per expert, learn family-stable utility."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
from robust import *
from sklearn.cluster import MiniBatchKMeans
def runbag(k,tr,ids):
 st=time.time();p,q,X,Q,Y,Z,inv,w,rev=extract(tr,ids);rng=np.random.default_rng(2109)
 # Derive family IDs exclusively from normalized complete training prescriptions.
 P=rng.standard_normal((H,64)).astype(np.float32)/8
 C=norm(norm(Y)@P)
 cl=MiniBatchKMeans(n_clusters=24,random_state=2109,n_init=3,batch_size=512,max_iter=40).fit_predict(C)
 n=np.bincount(cl,weights=w,minlength=24);perm=rng.permutation(24)
 BGE=np.load(DATA/'features/symptom_bge.npz')['vectors'].astype(np.float32);BGE=norm(BGE-BGE.mean(0))
 XI=norm(X);QI=norm(Q);XS=norm(X@BGE);QS=norm(Q@BGE)
 K=.65*(XI@XI.T)+.23*(XI@XI.T)**3+.12*(XS@XS.T)
 L=.65*(QI@XI.T)+.23*(QI@XI.T)**3+.12*(QS@XS.T)
 raw=[];pred=[]
 def fit(ww):
  mass=np.bincount(inv,weights=ww,minlength=len(p)).astype(np.float32)
  sums=np.zeros((len(p),H),np.float32);np.add.at(sums,inv,Z*ww[:,None]);prior=sums.sum(0)/mass.sum()
  prof=(X.T@sums+25*prior)/(X.T@mass+25)[:,None];lift=prior*np.exp(Q@np.log((prof+1e-6)/(prior+1e-6))/Q.sum(1,keepdims=True)**.65)
  lift[Q.sum(1)==1]=(Q@prof)[Q.sum(1)==1]
  kk=K.copy();kk.flat[::len(kk)+1]+=7/np.maximum(mass,.001)
  coef=cho_solve(cho_factor(kk,overwrite_a=True,check_finite=False),sums/np.maximum(mass[:,None],1e-7)-prior,check_finite=False)
  gp=np.maximum(prior+L@coef,0)
  ker=np.maximum(L,0)**6;k=(ker@sums+20*lift)/(ker@mass[:,None]+20)
  return (.6*gp+.4*k)
 raw=fit(w)
 # Six equally-sized disjoint groups of held-out families, each independent expert excludes 1/6.
 for fold in np.array_split(perm,6):
  ww=w.copy();ww[np.isin(cl,fold)]=0
  ww*=np.clip((n[cl]/np.mean(n))**-.18,.5,1.5)
  pred.append(fit(ww))
 m=np.mean(pred,0);s=np.std(pred,0)
 # Penalize prediction dominated by one or two families, with a capped uncertainty adjustment.
 out={'bag':m,'stable':np.maximum(m-.35*s,0),'bagmix':.5*raw+.5*m,'rawbag':raw}
 np.savez(OUT/f'bag_{k}.npz',ids=ids,**{n:scaled(a)[rev] for n,a in out.items()})
 print(k,round(time.time()-st,1),flush=True)
if __name__=='__main__':
 spl=json.load(open(OUT/'splits.json'));a=argparse.ArgumentParser();a.add_argument('--keys',nargs='+',default=list(spl)+KEYS);args=a.parse_args()
 for k in args.keys:
  if k in spl:runbag(k,spl[k]['train'],spl[k]['valid'])
  else:runbag(k,src[k],queries[k])
