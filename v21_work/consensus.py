"""Conservative intersection of two frozen development-selected branch predictions."""
import evaluate_prop as ep
import evaluate as e
import numpy as np,json,csv,hashlib
from common import *
from pathlib import Path
OUT=Path(__file__).resolve().parent
def main():
 a=json.load(open(OUT/'metrics.json'))['selected'];b=json.load(open(OUT/'v21_prop_metrics.json'))['selected'];result={};g=defaultdict(lambda:np.zeros(2));hard=np.zeros(2)
 for k in KEYS:
  d=ep.load(k,True);p1=e.predict(d,*a[1:4]);p2=e.predict(d,*b[1:4]);same=(np.sort(p1)==np.sort(p2)).all(1);p=d['pilot'].copy();p[same]=p1[same]
  if k!='test':
   result[k]=e.summary(d,p);delta=e.score(d,p)-d['oldscore']
   if k not in KEYS[:2]:
    for u,z,ok in zip(d['ids'],delta,d['keep']):
     if ok:g[f[u]]+=np.array([1,z])
    m=d['keep']&(d['jac']<.6);hard+=np.array([m.sum(),delta[m].sum()])
  else:
   path=OUT/'submission_v21_consensus.csv'
   with path.open('w',encoding='utf-8-sig',newline='') as fp:
    w=csv.writer(fp);w.writerow(['user_id','item_ids']);w.writerows((int(u),json.dumps(v.tolist(),separators=(',',':'))) for u,v in zip(d['ids'],p))
   result[k]={'changes':int((np.sort(p)!=np.sort(d['pilot'])).any(1).sum()),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
 G=np.array(list(g.values()));B=np.random.default_rng(2109).poisson(1,(4000,len(G)))@G
 result['review']={'delta':float(G[:,1].sum()/G[:,0].sum()),'n':int(G[:,0].sum()),'ci':np.quantile(B[:,1]/B[:,0],[.025,.975]).tolist(),'hard_delta':float(hard[1]/hard[0])}
 (OUT/'consensus_metrics.json').write_text(json.dumps(result,indent=2));print(result)
if __name__=='__main__':main()
