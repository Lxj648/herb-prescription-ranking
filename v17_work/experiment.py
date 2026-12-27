import os
os.environ['OPENBLAS_NUM_THREADS']='4'
os.environ['OMP_NUM_THREADS']='4'
import csv,json,hashlib
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from scipy.special import softmax
from scipy.optimize import minimize
ROOT=Path(__file__).resolve().parents[1]
C=ROOT/'V16_exact/cache'
DATA=ROOT/'Herb_Recommendation_2026/data'
OUT=Path(__file__).resolve().parent
KEYS=['grouped','block','audit','forward','calibration','matched','reserved7','test']
def load_data():
 f={int(r['user_id']):tuple(sorted(json.loads(r['symptom_ids']))) for r in csv.DictReader(open(DATA/'user_features.csv',encoding='utf-8-sig'))}
 yy=defaultdict(set)
 for r in csv.DictReader(open(DATA/'train_interactions.csv',encoding='utf-8-sig')):yy[int(r['user_id'])].add(int(r['item_id']))
 y={u:tuple(sorted(v)) for u,v in yy.items()}
 return f,y
f,y=load_data()
def group_folds(ids,ratios,seed):
 g=defaultdict(list)
 for u in ids:g[y[u]].append(u)
 buckets=np.split(np.random.default_rng(seed).permutation(len(g)),np.rint(np.cumsum(ratios[:-1])*len(g)).astype(int))
 m=list(g.values())
 return [sorted(u for j in b for u in m[j]) for b in buckets]
fit,select,audit=group_folds(sorted(y),(.8,.1,.1),2026)
dev=sorted(fit+select); block=dev[len(dev)//2:3*len(dev)//5]
excluded={y[u] for u in block}; blockfit=[u for u in dev if y[u] not in excluded]
ordered=sorted(y); held=ordered[len(y)*88//100:]; excluded={y[u] for u in held}; forward=[u for u in ordered[:len(y)*88//100] if y[u] not in excluded]
cal,calv=group_folds(forward,(.86,.14),9471)
spl=json.load(open(C/'result_validation_v2/split.json'))
src={'grouped':fit,'audit':fit,'block':blockfit,'forward':forward,'calibration':cal,'matched':spl['train'],'reserved7':spl['train'],'test':ordered}
expected={'grouped':select,'block':block,'audit':audit,'forward':held,'calibration':calv,'matched':spl['holdout'],'reserved7':spl['reserved_unused'],'test':sorted(set(f)-set(y))}
def hot(rows,n):
 a=np.zeros((len(rows),n),np.float32)
 for i,r in enumerate(rows):a[i,list(r)]=1
 return a
def norm(a,p=2):return a/np.maximum((np.abs(a)**p).sum(1,keepdims=True)**(1/p),1e-12)
def rank(x):return np.argsort(-x,axis=1,kind='stable')[:,:5]
def take(d,s):return np.take_along_axis(d['idx'],rank(s),1)
def changed(a,b):return (np.sort(a)!=np.sort(b)).any(1)
def scores(ids,p):
 return np.array([2*len(set(v)&set(y[int(u)]))/(5+len(y[int(u)])) for u,v in zip(ids,p)])
def read(path):
 return {int(r['user_id']):json.loads(r['item_ids']) for r in csv.DictReader(open(path,encoding='utf-8-sig'))}
par=np.load(C/'result_broad13/model.npz')
def restore(k,d,a):
 X=a['features'].astype(np.float32);X-=X.mean(1,keepdims=True)
 grp=np.where(~d['multi'],0,np.where(d['support']==0,1,2))
 logits=((X/par['scale'])*(par['coef'][0]+par['coef'][grp+1])[:,None,:]).sum(2)
 cand=take(d,.7*d['base']+.3*np.exp(logits-logits.max(1,keepdims=True)))
 base=d['pilot']; other=base.copy()
 m=(grp==2)&~d['protected']&changed(base,cand);other[m]=cand[m]
 v=np.load(C/f'result_single14/{k}.npz')
 r=np.load(C/f'result_robust15/{k}.npz')['scores']
 ix=rank(np.median(r,0)); pp=np.take_along_axis(v['ix'],ix,1)[v['rev']]
 rr=v['rows']; m=changed(pp,base[rr]);pred=other.copy();pred[rr[m]]=pp[m]
 return pred
def case_features(k,d):
 tr=src[k]; hist=defaultdict(set)
 for u in tr:hist[f[u]].add(y[u])
 cases=[(a,b) for a in hist for b in hist[a]]
 freq=Counter(b for a,b in cases); w=np.array([freq[b]**(-.5) for a,b in cases],np.float32)
 x=hot([a for a,b in cases],390); Y=hot([b for a,b in cases],805); z=Y*2/(5+Y.sum(1,keepdims=True))
 prior=w@z/w.sum()
 prof=(x.T@(w[:,None]*z)+20*prior)/(x.T@w+20)[:,None]
 label=norm(Y/(1+Y.sum(0))**.22)
 pos=defaultdict(list)
 for i,(a,b) in enumerate(cases):pos[b].append(i)
 rows=np.flatnonzero((d['support']>=1)&(d['support']<=4)&d['multi']&~d['protected'])
 ids=d['ids'][rows];q=hot([f[u] for u in ids],390)
 sim=np.clip(norm(q)@norm(x).T,0,1); exact=(sim>.99999).astype(np.float32); rate=norm(exact,1)@z
 label_sim=norm(exact@label)@label.T
 for i,u in enumerate(ids):
  for b in hist[f[u]]:sim[i,pos[b]]=0
 sim*=1-exact
 lift=prior*np.exp(q@np.log((prof+1e-6)/(prior+1e-6))/q.sum(1,keepdims=True)**.65)
 def est(ker):
  ww=ker*w;return (ww@z+10*lift)/(ww.sum(1,keepdims=True)+10)
 plain=est(sim**5); bridge=est(sim**4*label_sim**2*12)
 ix=d['idx'][rows]; base=d['base'][rows]
 def scale(a):return np.take_along_axis(a/np.maximum(a.max(1,keepdims=True),1e-8),ix,1)
 order=rank(base+.1*(scale(bridge)-scale(plain)))
 up=order>=5; down=~(order[:,:,None]==np.arange(5)).any(1)
 ii=np.arange(len(rows)); i=order[ii,up.argmax(1)]; j=down.argmax(1)
 ex=scale(rate)
 ok=(up.sum(1)==1)&(ex[ii,i]>ex[ii,j])
 result=d['pilot'].copy();result[rows[ok]]=np.take_along_axis(ix,order,1)[ok]
 return result,hist,prior,prof
def new_features(k,d,hist,prior,prof):
 # Estimated F1 contributions across independent contiguous source windows.
 ids=d['ids']; tr=src[k]; pats=list(dict.fromkeys(f[u] for u in ids)); pos={p:i for i,p in enumerate(pats)}
 inv=np.array([pos[f[u]] for u in ids]); q=hot(pats,390)
 # Distinct cases weighted by frequency, unweighted, singleton-specific, and robust window evidence.
 groups=defaultdict(list)
 for u in tr:groups[f[u]].append(u)
 cost=np.zeros((len(pats),805),np.float32); cnt=np.zeros(len(pats),np.float32)
 robust=cost.copy(); rb=cost.copy(); blockn=np.zeros(len(pats),np.float32)
 for i,p in enumerate(pats):
  known=groups.get(p,[])
  if not known:continue
  rx=hist[p]; zz=hot(list(rx),805); cost[i]=(zz*2/(5+zz.sum(1,keepdims=True))).mean(0);cnt[i]=len(rx)
  by=defaultdict(set)
  for u in known:by[u//256].add(y[u])
  mats=[]
  for cases in by.values():
   z=hot(list(cases),805); mats.append((z*2/(5+z.sum(1,keepdims=True))).mean(0))
  m=np.array(mats); robust[i]=m.mean(0); rb[i]=np.maximum(m.mean(0)-.35*m.std(0)/np.sqrt(len(m)),0);blockn[i]=len(m)
 # Profile uses only training. shrink direct empirical rates toward multi-symptom conditionals.
 lift=prior*np.exp(q@np.log((prof+1e-6)/(prior+1e-6))/q.sum(1,keepdims=True)**.65)
 rates=[]
 for a,n in [(cost,cnt),(robust,blockn),(rb,blockn)]:
  for strength in [3,15]:
   rates.append((a*n[:,None]+strength*lift)/(n[:,None]+strength))
 # full 805 scores -> old 36 candidates
 out=[]
 for a in rates+[lift]:
  scaled=a/np.maximum(a.max(1,keepdims=True),1e-8)
  out.append(np.take_along_axis(scaled[inv],d['idx'],1))
 return np.stack(out,axis=2)
def main():
 seen=set(); results={}
 for k in KEYS:
  d=dict(np.load(C/f'temporary/herb_discount11_{k}.npz')); a=dict(np.load(C/f'result_broad13/{k}.npz'))
  ids=d['ids'].tolist()
  assert set(expected[k])==set(ids),(k,len(expected[k]),len(ids),len(set(ids)&set(expected[k])))
  if k!='test':
   assert not set(src[k])&set(ids)
   assert not {y[u] for u in src[k]}&{y[u] for u in ids}
   reward=np.array([[(2/(5+len(y[u]))) if v in y[u] else 0 for v in ix] for u,ix in zip(ids,d['idx'])])
   assert np.allclose(reward,a['reward'])
  v15=restore(k,d,a);bridge,hist,prior,prof=case_features(k,d)
  base=d['pilot']; v16=v15.copy();m=changed(bridge,base)&~changed(v15,base);v16[m]=bridge[m]
  if k=='test':
   for name,p,path in [('base',base,'branches/result_global10/pilot/submission.csv'),('v15',v15,'branches/result_robust15/experimental/submission.csv'),('bridge',bridge,'branches/result_case_bridge12/submission.csv'),('v16',v16,'reference/submission.csv')]:
    target=read(ROOT/'V16_exact'/path)
    print('MATCH',name,dict(zip(ids,p.tolist()))==target, sum(set(v)==set(target[u]) for u,v in zip(ids,p)),flush=True)
  else:
   keep=np.array([y[u] not in seen for u in ids]);seen.update(y[u] for u in ids)
   b=scores(ids,base);v=scores(ids,v16);v1=scores(ids,v15)
   results[k]={'n':len(ids),'base':b.mean(),'v15':v1.mean(),'v16':v.mean(),'clean_n':int(keep.sum()),'clean_base':b[keep].mean(),'clean_v16':v[keep].mean(),'clean_delta':(v-b)[keep].mean(),'changes':int(changed(base,v16).sum())}
   print(k,results[k],flush=True)
  feat=new_features(k,d,hist,prior,prof)
  np.savez(OUT/f'{k}.npz',**d,reward=a['reward'],broad=a['features'],new=feat,v15=v15,v16=v16,bridge=bridge,keep=keep if k!='test' else np.ones(len(ids),bool))
 (OUT/'reproduction.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':main()
