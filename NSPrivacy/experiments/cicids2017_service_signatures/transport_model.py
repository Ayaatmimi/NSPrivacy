"""Class-conditional private likelihood corrections on the separate model-calibration cohort."""
import argparse
import csv
import json
import math
from pathlib import Path
import numpy as np
from scipy.special import softmax
from threadpoolctl import threadpool_limits
from paired_study import encode, split_ids, make_tree, logits, noisy, metrics, net, sample_members
from prepare_transport import FIELDS

def bucket(x,edges):
    edges=np.asarray(edges)
    return np.where(np.isfinite(x),np.searchsorted(edges,x,side='right'),len(edges)+1),len(edges)+2

def signature(x,name):
    windows=(0,1,64,256,1024,4096,8192,8193,16384,16385,32768,32769,65535,65536)
    if name=='window':
        parts=[bucket(x[:,0],windows),bucket(x[:,1],(0,1,20,21,24,28,32,33,40))]
    elif name=='flags':
        parts=[bucket(x[:,0],windows),bucket(x[:,1],(0,20,21,32,33)),bucket(x[:,4],(.5,)),bucket(x[:,5],(.5,))]
    elif name=='payload':
        parts=[bucket(x[:,2],(1,8,32,64,128,256,512)),bucket(x[:,3],(1,2,4,8,32)),
               bucket(x[:,6],(0.01,32,128,512)),bucket(x[:,7],(0.01,32,128,512))]
    else: raise ValueError(name)
    idx=np.zeros(len(x),dtype=int)
    size=1
    for bins,width in parts:
        idx=idx*width+bins
        size*=width
    return idx,size

def likelihood(noisy_hist):
    width=noisy_hist.shape[1]
    scale=1/math.log(65536/math.ceil(65536*math.exp(-.114)))
    keep=np.maximum(0,noisy_hist-scale*np.log(width))
    pooled=(keep.sum(0)+1)/(keep.sum()+width)
    counts=keep+3*scale*pooled
    return np.log(counts/counts.sum(1,keepdims=True))

def add_evidence(z,code,table,names):
    # Use likelihood ratios relative to common evidence. Cap the influence of one correction.
    added=table[:,code].T
    baseline=added[:,names.index('Benign')].copy()
    evidence=np.clip(added-baseline[:,None],-6,6)
    scores=z+evidence
    inf=names.index('Infiltration')
    # This tiny class retains the original student decision and probability mass.
    # Preserve its prior winner status while allowing the remaining seven to re-rank.
    mask=np.arange(z.shape[1])!=inf
    prob=softmax(scores[:,mask].astype(float),axis=1)
    original=softmax(z.astype(float),axis=1)
    p_inf=original[:,inf]
    boundary=prob.max(1)/(1+prob.max(1))
    p_inf=np.where(z.argmax(1)==inf,np.maximum(p_inf,boundary+1e-8),np.minimum(p_inf,boundary-1e-8))
    out=np.empty_like(original)
    out[:,inf]=p_inf
    out[:,mask]=(1-p_inf[:,None])*prob
    return out

def run(args):
    root=args.root
    root.mkdir(exist_ok=True)
    with np.load(args.data) as d,np.load(args.extra) as aux:
        assert aux['fields'].tolist()==list(FIELDS)
        y=d['y_val'].astype(int)
        yt=d['y_train'].astype(int)
        sel=split_ids(d['source_row_train'])
        yc=yt[sel]
        names=d['classes'].tolist()
        members,non=sample_members(yt,y)
        train,widths=encode(d['x_train'],False)
        use=np.vstack((encode(d['x_val'],False)[0],train[np.concatenate(members)]))
        et=aux['train']
        xc=et[sel]
        xe=np.vstack((aux['val'],et[np.concatenate(members)]))
        base_cal=train[sel]
    del train,et
    return evaluate(args,root,names,y,non,yc,widths,use,xc,xe,base_cal)

def evaluate(args,root,names,y,non,yc,widths,use,xc,xe,base_cal):
    rows=[]
    for seed in net.SEEDS:
        with np.load(args.base/f'common_{seed}.npz') as cm,np.load(args.base/f'pairs_{seed}.npz') as pairs:
            tree=make_tree(dict(cm),dict(pairs),names,widths,False)
        with np.load(args.base/f'model_{seed}.npz') as m: w=dict(m)
        z=logits(tree,w,use)
        for name in ('window','flags','payload'):
            train_code,n=signature(xc,name); eval_code,_=signature(xe,name)
            f=root/f'{name}_{seed}.npy'
            if not f.exists():
                if args.verify: raise FileNotFoundError(f)
                raw=np.bincount(yc*n+train_code,minlength=8*n).reshape(8,n)
                with f.with_suffix('.tmp').open('wb') as out: np.save(out,noisy(raw,.114))
                f.with_suffix('.tmp').replace(f)
            tab=likelihood(np.load(f))
            p=add_evidence(z,eval_code,tab,names)
            st,conf=metrics(p,y,non,names)
            st['BA_other7_pct']=100*np.mean((conf.diagonal()/conf.sum(1))[np.array(names)!='Infiltration'])
            assert conf.sum()==252235 and np.isclose(st['macro_F1'],np.mean(2*conf.diagonal()/(conf.sum(0)+conf.sum(1))))
            rows.append(dict(method=name,seed=seed,**st))
            cf=root/f'confusion_{name}_{seed}.json'
            doc=dict(classes=names,counts=conf.tolist())
            if args.verify: assert json.loads(cf.read_text())==doc
            else: cf.write_text(json.dumps(doc))
            print(name,seed,round(st['BA_pct'],3),round(st['macro_F1'],3),flush=True)
    f=root/'per_seed.csv'
    if args.verify:
        with f.open() as h: old=list(csv.DictReader(h))
        assert len(old)==len(rows) and all(all(np.isclose(v,float(o[k])) for k,v in r.items() if k!='method') and r['method']==o['method'] for o,r in zip(old,rows))
    else:
        with f.open('w',newline='') as h:
            writer=csv.DictWriter(h,rows[0]);writer.writeheader();writer.writerows(rows)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=Path('cic7.npz'))
    p.add_argument('--extra',type=Path,default=Path('transport.npz'))
    p.add_argument('--base',type=Path,default=Path('base'))
    p.add_argument('--root',type=Path,default=Path('results'))
    p.add_argument('--verify',action='store_true')
    with threadpool_limits(limits=1): run(p.parse_args())
