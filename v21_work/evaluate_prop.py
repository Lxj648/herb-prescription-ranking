import evaluate as e
import numpy as np
old=e.load
def load(k,cache=False):
 d=old(k,cache);a=dict(np.load(e.OUT/f'prop_{k}.npz'));assert np.array_equal(a.pop('ids'),d['ids'])
 d['a'].update(a);d['a']['propavg']=(a['prop0.45']+a['prop0.85'])/2
 d['a']['propensemble']=(d['a']['propavg']+d['a']['ensemble'])/2
 d['a']['proprobust']=(d['a']['propavg']+d['a']['robustensemble'])/2
 return d
e.load=load
if __name__=='__main__':e.main(['prop0.45','prop0.85','propavg','propensemble','proprobust'],'v21_prop')
