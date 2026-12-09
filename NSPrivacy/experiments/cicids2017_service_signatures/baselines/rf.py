from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from data import OUT as out, sample_members, metrics
from threadpoolctl import threadpool_limits
def features(main, extra):
    # Public bounds, no estimated extrema. Clip missing signed values to the lower bound.
    maxima=np.log1p([65535,2**32,65535,65535,2**32,2**32,65535,65535,65535])
    ext=extra[:,[0,2]].astype(float)
    ext=np.log1p(np.maximum(0,np.nan_to_num(ext,nan=0)))
    xs=np.column_stack((main,ext))
    return np.rint(63*np.clip(xs/maxima,0,1)).astype(np.uint8)

def main():
    method = 'rf'
    with np.load('paired_study/cic7.npz') as d,np.load('transport_study/transport.npz') as e,np.load('table3_matched/extra_test_local.npz') as t:
        x=features(d['x_train'],e['train']);y=d['y_train'];ty=d['y_test'];names=d['classes'].tolist()
        members,non=sample_members(y,ty)
        xe=np.vstack((features(d['x_test'],t['extra']),x[np.concatenate(members)]))
    # Collapse exact post-encoding duplicates; retain every record's multiplicity.
    joint,freq=np.unique(np.column_stack([x,y]).astype(np.uint8),axis=0,return_counts=True)
    xx=joint[:,:-1]; yy=joint[:,-1];rows=[]; conf={}
    priors=np.bincount(y)/len(y)
    for seed in (42,123,456,789,1024):
        probs=np.zeros((len(xe),8))
        rng=np.random.default_rng(seed)
        for _ in range(100):
            weight=rng.multinomial(len(y),freq/freq.sum())/(8*priors[yy])
            take=weight>0
            clf=DecisionTreeClassifier(max_features='sqrt',random_state=int(rng.integers(2**31)))
            clf.fit(xx[take],yy[take],sample_weight=weight[take])
            probs[:,clf.classes_]+=clf.predict_proba(xe)
        probs/=100
        stat,cm=metrics(probs,ty,non,names)
        rows.append(dict(epsilon=np.inf,seed=seed,**stat))
        conf[str(seed)]=cm.tolist()
        pd.DataFrame(rows).to_csv(out/f'{method}_test.csv',index=False)
        (out/f'{method}_confusions.json').write_text(json.dumps({'labels':names,'matrices':conf}))
        print(method,seed,stat['BA_pct'],flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=1):main()
