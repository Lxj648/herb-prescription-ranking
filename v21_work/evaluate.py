"""Fixed procedure: family0/1 + cached grouped/block for selection, family2/3 and five cached folds for checks."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
import sys,json,csv,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'v19_work'))
from common import *
OUT=Path(__file__).resolve().parent
def top(a,k=5):return np.argsort(-a,axis=1,kind='stable')[:,:k].copy()
def load(k,old=False):
 a=dict(np.load(OUT/f'{k}.npz'));g=dict(np.load(OUT/f'bag_{k}.npz'))
 ids=a.pop('ids');assert np.array_equal(ids,g.pop('ids'));a.update(g)
 if old:
  gn=np.load(ROOT/'v20_work'/f'{k}.npz');to=np.load(ROOT/'v20_work'/f'topic_{k}.npz')
 else:
  gn=np.load(OUT/f'gnn_{k}.npz');to=np.load(OUT/f'topic_{k}.npz')
 assert np.array_equal(ids,gn['ids']) and np.array_equal(ids,to['ids'])
 a['v20']=.5*gn['mix']+.5*to['topicmix']
 a['ensemble']=(a['v20']+a['bagmix']+a['mix'])/3
 a['robustensemble']=(a['robust']+a['stable']+a['v20'])/3
 Z=np.zeros((len(ids),805),np.float32)
 if k!='test':
  for i,u in enumerate(ids):Z[i,list(y[u])]=2/(5+len(y[u]))
 r=np.arange(len(ids))[:,None];data={'ids':ids,'a':a,'Z':Z,'r':r}
 if old:
  d=dict(np.load(ROOT/'v17_work'/f'{k}.npz'));assert np.array_equal(ids,d['ids'])
  base=d['base'].copy();ix=d['idx'];p=d['pilot'];sel=(ix[:,:,None]==p[:,None,:]).any(2)
  base+=sel*np.maximum(np.where(~sel,base,-10).max(1,keepdims=True)-np.where(sel,base,10).min(1,keepdims=True)+1e-6,0)
  bf=np.zeros_like(Z);bf[r,ix]=base
  data.update(d,basefull=bf,oldscore=Z[r,p].sum(1))
  if k!='test':data['jac']=np.load(OUT/f'jaccard_{k}.npy')
 return data
def score(d,p):return d['Z'][d['r'],p].sum(1)
def scope(d,s):
 n=d['support'];m=d['multi'];return {'all':np.ones_like(m,bool),'single':~m,'multi':m,'novel':m&(n==0),'known':m&(n>0)}[s]&~d['protected']
def predict(d,m,alpha,s):
 if m=='correction':
  val=d['basefull']+alpha*(d['a']['shift05']-d['a']['latent'])
 else:val=(1-alpha)*d['basefull']+alpha*d['a'][m]
 p=top(val);use=scope(d,s);p[~use]=d['pilot'][~use]
 return p
def summary(d,p):
 delta=score(d,p)-d['oldscore'];keep=d['keep'];hard=keep&(d['jac']<.60)
 return [float(delta[keep].mean()),float(delta[hard].mean()),int((np.sort(p)!=np.sort(d['pilot'])).any(1).sum())]
def main(methods=None,tag="v21"):
 family=['family0','family1','family2','family3'];F={k:load(k) for k in family};D={k:load(k,True) for k in KEYS}
 diag={}
 for k,d in F.items():
  diag[k]={m:float(score(d,top(v)).mean()) for m,v in d['a'].items()}
  print(k,diag[k],flush=True)
 # Model selection uses only family0/1. Favor a gain in both against the strong empirical proxy.
 methods=methods or ['mix','delta','robust','bag','stable','bagmix','rawbag','ensemble','robustensemble']
 def familymerit(m):
  vals=[diag[k][m]-diag[k]['proxy'] for k in family[:2]]
  return min(vals)*.7+np.mean(vals)*.3
 order=sorted(methods,key=familymerit,reverse=True);eligible=order[:3]+['correction']
 # Blend and gate selection on grouped/block, equal emphasis on old hard cases and overall.
 rules=[]
 for m in eligible:
  for a in [.10,.20,.35,.50,.70]:
   pp={k:top(D[k]['basefull']+a*(D[k]['a']['shift05']-D[k]['a']['latent'])) if m=='correction' else top((1-a)*D[k]['basefull']+a*D[k]['a'][m]) for k in KEYS[:2]}
   for s in ['all','single','multi','novel','known']:
    vals=[]
    for k in KEYS[:2]:
     d=D[k];p=pp[k].copy();use=scope(d,s);p[~use]=d['pilot'][~use];vals.append(summary(d,p))
    x=np.array(vals)[:,:2];merit=.7*x.min()+.3*x.mean()
    rules.append((float(merit),m,a,s,vals))
 rules.sort(reverse=True);chosen=rules[0];_,m,a,s,_=chosen;result={};agg=defaultdict(lambda:np.zeros(2));sumhard=np.zeros(2)
 for k,d in D.items():
  p=predict(d,m,a,s);chg=(np.sort(p)!=np.sort(d['pilot'])).any(1)
  if k!='test':
   result[k]=summary(d,p);delta=score(d,p)-d['oldscore']
   if k not in KEYS[:2]:
    for u,z,ok in zip(d['ids'],delta,d['keep']):
     if ok:agg[f[u]]+=np.array([1,z])
    hard=d['keep']&(d['jac']<.6);sumhard+=np.array([hard.sum(),delta[hard].sum()])
  else:
   path=OUT/f'submission_{tag}.csv'
   with path.open('w',encoding='utf-8-sig',newline='') as fp:
    w=csv.writer(fp);w.writerow(['user_id','item_ids']);w.writerows((int(u),json.dumps(v.tolist(),separators=(',',':'))) for u,v in zip(d['ids'],p))
   result[k]={'changes':int(chg.sum()),'swaps':int((5-(p[:,:,None]==d['pilot'][:,None,:]).any(2).sum(1)).sum()),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
 A=np.array(list(agg.values()));b=np.random.default_rng(2101).poisson(1,(4000,len(A)))@A
 result['review']={'n':int(A[:,0].sum()),'delta':float(A[:,1].sum()/A[:,0].sum()),'ci':np.quantile(b[:,1]/b[:,0],[.025,.975]).tolist(),'hard_n':int(sumhard[0]),'hard_delta':float(sumhard[1]/sumhard[0])}
 report={'family':diag,'family_development_order':[(m,familymerit(m)) for m in order],'selected':chosen,'result':result,'rules':rules[:10]}
 (OUT/('metrics.json' if tag=='v21' else f'{tag}_metrics.json')).write_text(json.dumps(report,indent=2));print('SELECT',chosen,result,flush=True)
if __name__=='__main__':main()
