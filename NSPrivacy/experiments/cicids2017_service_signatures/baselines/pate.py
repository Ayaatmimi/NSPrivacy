"""PATE on synthetic queries from a disjoint, privately counted, unlabeled auxiliary shard."""
import sys
import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from data import arrays,categories,SEEDS,OUT
from score import select_and_score,offsets
from routed_model import mix
def queries(z,widths,count,eps,rng):
    # Conditional distributions form a fixed directed tree over discrete features.
    parents=[-1,0,0,2,0,4,0,6,2]
    out=np.empty((count,len(widths)),dtype='int16')
    for j,(w,parent) in enumerate(zip(widths,parents)):
        height=widths[parent] if parent>=0 else 1
        k=z[:,j].astype(int)+(w*z[:,parent].astype(int) if parent>=0 else 0)
        hist=np.bincount(k,minlength=w*height).reshape(height,w)
        mass=np.maximum(hist+rng.laplace(0,len(widths)/eps,hist.shape),0.)+1.
        for r in range(height):
            mask=out[:,parent]==r if parent>=0 else np.ones(count,bool)
            # Temper frequent categories to increase query coverage.
            p=mass[r]**.65
            out[mask,j]=rng.choice(w,size=mask.sum(),p=p/p.sum())
    return out
def main(nteachers):
    x,y,val,v,test,yt,names,non,ids=arrays()
    z,widths=categories(x); zv=categories(val)[0]; zt=categories(test)[0]
    aux=mix(ids.astype('uint64')^np.uint64(82711))%5==0
    za=z[aux]; z,y,ids=z[~aux],y[~aux],ids[~aux]
    for eps in [1.,.114]:
        n=64 if nteachers==10 else 512
        mu=brentq(lambda m:ndtr(m/2-eps/m)-np.exp(eps)*ndtr(-m/2-eps/m)-1e-5,.0001,3)
        sigma=np.sqrt(2*n)/mu*(1+1e-10)
        for seed in SEEDS:
            path=OUT/f'pate_queries_{nteachers}_{eps}_{seed}.npz'
            if not path.exists():
                rng=np.random.default_rng()
                sx=queries(za,widths,n,eps,rng)
                shards=mix(ids.astype('uint64')^np.uint64(seed))%nteachers
                order=np.argsort(shards);groups=np.split(order,np.searchsorted(shards[order],np.arange(1,nteachers)))
                votes=np.zeros((n,8),int)
                for i,idx in enumerate(groups):
                    if len(idx):
                        tree=DecisionTreeClassifier(min_samples_leaf=1,class_weight='balanced',random_state=seed+i)
                        tree.fit(z[idx],y[idx]); pred=tree.predict(sx)
                    else:pred=np.zeros(n,int)
                    votes[np.arange(n),pred]+=1
                sy=(votes+rng.normal(0,sigma,votes.shape)).argmax(1)
                np.savez_compressed(path,x=sx,y=sy)
            with np.load(path) as d:sx,sy=d['x'],d['y']
            clf=RandomForestClassifier(n_estimators=150,random_state=seed,n_jobs=1).fit(sx,sy)
            def probs(x):
                p=np.zeros((len(x),8))
                p[:,clf.classes_]=clf.predict_proba(x)
                return p
            pv,pt=probs(zv),probs(zt)
            lp=np.log((np.bincount(sy,minlength=8)+1)/(len(sy)+8))
            grid=['0','-0.5','-1']
            select_and_score('PATE_'+str(nteachers),eps,seed,((s,offsets(pv,lp,s)) for s in grid),lambda s:offsets(pt,lp,s),v,yt,names,non,dict(teachers=nteachers,queries=n,sigma=sigma,delta=1e-5))
if __name__=='__main__':main(int(sys.argv[1]))
