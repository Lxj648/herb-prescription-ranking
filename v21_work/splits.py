"""Reproducible label-family isolation. Every validation formula is below max Jaccard threshold to every retained train formula."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'v19_work'))
from common import *
from scipy.sparse import csr_matrix
OUT=Path(__file__).resolve().parent
def build(seed,threshold=.60,n=1600):
 # Split by complete prescription identity, then purge every remaining near-neighbour.
 ids=sorted(y);groups=defaultdict(list)
 for u in ids:groups[y[u]].append(u)
 rx=list(groups);mat=csr_matrix(hot(rx,805));sz=np.asarray(mat.sum(1)).ravel()
 rng=np.random.default_rng(seed);order=rng.permutation(len(rx));va=[];vrows=[]
 for i in order:
  va.extend(groups[rx[i]]);vrows.append(i)
  if len(va)>=n:break
 purged=np.zeros(len(rx),bool);maxsim=np.zeros(len(rx),np.float32)
 for st in range(0,len(vrows),96):
  sub=np.array(vrows[st:st+96]);inter=(mat[sub]@mat.T).toarray();sim=inter/np.maximum(sz[sub,None]+sz-inter,1)
  maxsim=np.maximum(maxsim,sim.max(0));purged|=np.any(sim>=threshold-1e-7,axis=0)
 tr=sorted(u for i,r in enumerate(rx) if not purged[i] for u in groups[r]);va=sorted(va)
 assert not set(va)&set(tr)
 print(seed,threshold,'train',len(tr),'valid',len(va),'purge',len(ids)-len(tr)-len(va),'max retained',float(maxsim[~purged].max()),flush=True)
 return {'train':tr,'valid':va,'threshold':threshold,'max_jaccard':float(maxsim[~purged].max())}
if __name__=='__main__':
 res={f'family{i}':build(seed,th) for i,(seed,th) in enumerate([(91431,.60),(22131,.60),(89147,.60),(77124,.52)])}
 (OUT/'splits.json').write_text(json.dumps(res))
