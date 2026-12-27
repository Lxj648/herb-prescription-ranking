"""Fit the V20 independent networks afresh on purged folds, not cached original folds."""
import sys,json,argparse
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'v20_work'));import train,topics
OUT=Path(__file__).resolve().parent
train.OUT=OUT/'gnn';train.OUT.mkdir(exist_ok=True);topics.OUT=OUT
spl=json.load(open(OUT/'splits.json'))
a=argparse.ArgumentParser();a.add_argument('--keys',nargs='+',default=list(spl));args=a.parse_args()
for k in args.keys:
 for mod in [train,topics]:
  mod.src[k]=spl[k]['train'];mod.queries[k]=spl[k]['valid']
 train.run(k,36);(train.OUT/f'{k}.npz').rename(OUT/f'gnn_{k}.npz') # robust writes same path, avoid race? train writes temp same name
 topics.run(k)
