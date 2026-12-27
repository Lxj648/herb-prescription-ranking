"""Compute similarity strata for existing cached V10 validation predictions."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'v19_work'))
from common import *
from scipy.sparse import csr_matrix
OUT=Path(__file__).resolve().parent
for k in KEYS[:-1]:
 a=csr_matrix(hot(list({y[u] for u in src[k]}),805));b=csr_matrix(hot([y[u] for u in queries[k]],805));an=np.asarray(a.sum(1)).ravel();bn=np.asarray(b.sum(1)).ravel();v=[]
 for j in range(0,len(queries[k]),128):
  c=(b[j:j+128]@a.T).toarray();v.extend((c/np.maximum(bn[j:j+128,None]+an-c,1)).max(1))
 np.save(OUT/f'jaccard_{k}.npy',np.array(v));print(k,flush=True)
