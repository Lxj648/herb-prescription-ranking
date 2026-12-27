"""Shared course data, feature helpers, and validation splits for V21."""
import os,csv,json
from pathlib import Path
from collections import defaultdict
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
DATA=Path(os.environ.get('HERB_DATA_ROOT',ROOT/'Herb_Recommendation_2026'))
ANCHOR_ROOT=Path(os.environ.get('HERB_ANCHOR_ROOT',ROOT/'anchor'))
f={int(r['user_id']):tuple(sorted(json.loads(r['symptom_ids']))) for r in csv.DictReader(open(DATA/'data/user_features.csv',encoding='utf-8-sig'))}
yy=defaultdict(set)
for r in csv.DictReader(open(DATA/'data/train_interactions.csv',encoding='utf-8-sig')):yy[int(r['user_id'])].add(int(r['item_id']))
y={u:tuple(sorted(v)) for u,v in yy.items()}
def hot(rows,n):
 a=np.zeros((len(rows),n),np.float32)
 for i,r in enumerate(rows):a[i,list(r)]=1
 return a
def norm(a,p=2):return a/np.maximum((np.abs(a)**p).sum(1,keepdims=True)**(1/p),1e-12)
def group_folds(ids,ratios,seed):
 g=defaultdict(list)
 for u in ids:g[y[u]].append(u)
 buckets=np.split(np.random.default_rng(seed).permutation(len(g)),np.rint(np.cumsum(ratios[:-1])*len(g)).astype(int))
 m=list(g.values());return [sorted(u for j in b for u in m[j]) for b in buckets]
ordered=sorted(y);fit,select,audit=group_folds(ordered,(.8,.1,.1),2026)
dev=sorted(fit+select);block=dev[len(dev)//2:3*len(dev)//5];excluded={y[u] for u in block};blockfit=[u for u in dev if y[u] not in excluded]
tail=ordered[len(ordered)*88//100:];excluded={y[u] for u in tail};forward=[u for u in ordered[:len(ordered)*88//100] if y[u] not in excluded]
cal,calv=group_folds(forward,(.86,.14),9471)
src={'grouped':fit,'block':blockfit,'audit':fit,'forward':forward,'calibration':cal,'test':ordered}
queries={'grouped':select,'block':block,'audit':audit,'forward':tail,'calibration':calv,'test':sorted(set(f)-set(y))}
special=ANCHOR_ROOT/'reference/split.json'
if special.is_file():
 spl=json.load(open(special));src.update(matched=spl['train'],reserved7=spl['train']);queries.update(matched=spl['holdout'],reserved7=spl['reserved_unused'])
KEYS=['grouped','block','audit','forward','calibration','matched','reserved7','test']
KEYS=[k for k in KEYS if k in src]


def training_partitions():
    """Combine cached-validation splits with the optional family stress splits."""
    path = Path(__file__).with_name('splits.json')
    family = json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}
    return {**family, **{key: {'train': src[key], 'valid': queries[key]} for key in KEYS}}
