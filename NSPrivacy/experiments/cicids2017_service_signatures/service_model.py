"""Private service-conditioned thresholds for a frozen NSPrivacy student."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from scipy.special import softmax
from threadpoolctl import threadpool_limits
from paired_study import encode, split_ids, make_tree, logits, noisy, metrics, net, sample_members
from prepare_transport import FIELDS

EDGES=np.array([-40,-28,-20,-14,-9,-6,-4,-2,0,2,4,6,9,12,16,20,24,32,40,56],float)
ZERO=int(np.flatnonzero(EDGES==0)[0])

def routes(x,z,names):
    target=np.full(len(x),names.index('Botnet'))
    for ports,name in [((21,22),'Brute Force'),((80,443),'Web Attack')]:
        is_service=np.isin(x[:,0],np.log1p(np.asarray(ports,dtype=float)).astype(np.float32))
        target[is_service]=names.index(name)
    masked=z.copy();ix=np.arange(len(target))
    masked[ix,target]=-np.inf
    alt=masked.argmax(1)
    return target,alt,z[ix,alt]-z[ix,target]

def categories(aux,name):
    if name=='service': return np.zeros(len(aux),int),1
    if name=='reverse':
        x=aux[:,0]
        return np.select([x<0,x==0,x<=1024,x<=8192,x<=32768],[0,1,2,3,4],default=5),6
    if name=='size':
        x=aux[:,8]/np.maximum(1,aux[:,3])
        return np.searchsorted([1,32,96,256,768],x),6
    raise ValueError(name)

def release_rule(route,category,labels,names,width):
    t,alt,gap=route; inf=names.index('Infiltration')
    targets=sorted([names.index(k) for k in ('Brute Force','Web Attack','Botnet')])
    n=noisy(np.bincount(labels,minlength=8),.024)
    m=len(EDGES)+1
    ok=(alt!=inf)&((labels==alt)|(labels==t))
    shape=(3,8,width,m,2)
    side=labels==t
    bins=np.searchsorted(EDGES,gap,side='left')
    ids=((((np.searchsorted(targets,t)*8+alt)*width+category)*m+bins)*2+side)[ok]
    hist=noisy(np.bincount(ids,minlength=np.prod(shape)).reshape(shape),.09)
    rules=np.zeros((8,8,width))
    for ti,target in enumerate(targets):
        for a in range(8):
            if a in (target,inf): continue
            nt=max(n[target],64); na=max(n[a],64)
            gain=hist[ti,a,:,:,1]/nt-hist[ti,a,:,:,0]/na
            cumulative=np.cumsum(gain,axis=1)[:,:-1]
            cumulative-=cumulative[:,[ZERO]]
            # Shrink uncertain candidates towards the existing decision. Permit larger
            # changes when the positive class is well supported in this cell.
            scale=np.sqrt(2)/.09*np.hypot(1/nt,1/na)
            distance=np.sqrt(np.abs(np.arange(len(EDGES))-ZERO))
            penalty=0.75*scale*distance
            # A shared parent threshold gives low-support subgroups a default.
            parent=np.argmax(cumulative.sum(0)-np.sqrt(width)*penalty)
            pooled=cumulative.sum(0)/width
            pooled-=pooled[parent]
            objective=cumulative+.4*pooled-penalty
            rules[target,a]=EDGES[np.argmax(objective,axis=1)]
    return rules

def apply(z,route,category,rules,names):
    t,alt,gap=route
    out=z.astype(float)
    active=alt!=names.index('Infiltration')
    rows=np.flatnonzero(active)
    out[rows,t[rows]]+=rules[t[rows],alt[rows],category[rows]]
    return softmax(out,axis=1)

def run(args):
    root=args.root;root.mkdir(exist_ok=True)
    with np.load(args.data) as d,np.load(args.extra) as aux:
        assert aux['fields'].tolist()==list(FIELDS)
        names=d['classes'].tolist();yt=d['y_train'];yv=d['y_val'].astype(int)
        sel=split_ids(d['source_row_train'])
        mem,non=sample_members(yt,yv)
        tx=d['x_train'];vp=np.vstack((d['x_val'],tx[np.concatenate(mem)]));tp=tx[sel];del tx
        tc,widths=encode(tp,False);vc,_=encode(vp,False)
        ax=aux['train'];at=ax[sel];av=np.vstack((aux['val'],ax[np.concatenate(mem)]));del ax
    rows=[]
    for seed in net.SEEDS:
        with np.load(args.base/f'common_{seed}.npz') as h,np.load(args.base/f'pairs_{seed}.npz') as p:
            tree=make_tree(dict(h),dict(p),names,widths,False)
        with np.load(args.base/f'model_{seed}.npz') as m: w=dict(m)
        z=logits(tree,w,vc);rv=routes(vp,z,names)
        rt=routes(tp,logits(tree,w,tc),names) if not args.verify else None
        for name in ('service','reverse','size'):
            cat,width=categories(at,name)
            f=root/f'{name}_{seed}.npy'
            if not f.exists():
                if args.verify: raise FileNotFoundError(f)
                with f.with_suffix('.tmp').open('wb') as handle:np.save(handle,release_rule(rt,cat,yt[sel],names,width))
                f.with_suffix('.tmp').replace(f)
            cv,_=categories(av,name)
            prob=apply(z,rv,cv,np.load(f),names)
            stats,cm=metrics(prob,yv,non,names)
            stats['BA_other7_pct']=100*np.mean((cm.diagonal()/cm.sum(1))[np.array(names)!='Infiltration'])
            assert cm.sum()==252235 and np.isclose(stats['macro_F1'],np.mean(2*cm.diagonal()/(cm.sum(0)+cm.sum(1))))
            rows.append(dict(method=name,seed=seed,**stats))
            key=root/f'confusion_{name}_{seed}.json'
            record=dict(classes=names,counts=cm.tolist())
            if args.verify: assert json.loads(key.read_text())==record
            else:key.write_text(json.dumps(record))
            print(name,seed,round(stats['BA_pct'],3),round(stats['macro_F1'],3),flush=True)
    file=root/'per_seed.csv'
    if args.verify:
        with file.open() as h: prev=list(csv.DictReader(h))
        assert len(prev)==len(rows) and all(all(np.isclose(float(o[k]),v) for k,v in r.items() if k!='method') and o['method']==r['method'] for o,r in zip(prev,rows))
    else:
        with file.open('w',newline='') as h:
            writer=csv.DictWriter(h,rows[0]);writer.writeheader();writer.writerows(rows)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=Path('cic7.npz'));p.add_argument('--extra',type=Path,default=Path('transport.npz'))
    p.add_argument('--base',type=Path,default=Path('base'));p.add_argument('--root',type=Path,default=Path('service_results'))
    p.add_argument('--verify',action='store_true')
    with threadpool_limits(limits=1): run(p.parse_args())
