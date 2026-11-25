"""Use privately counted transport signatures to correct class predictions."""
import argparse
import csv
import json
import math
from pathlib import Path
import numpy as np
from scipy.special import softmax
from threadpoolctl import threadpool_limits
from paired_study import encode, split_ids, make_tree, logits, noisy, metrics, net, sample_members

def mix(x):
    v=x.astype(np.uint64)+np.uint64(0x9e3779b97f4a7c15)
    v=(v^(v>>30))*np.uint64(0xbf58476d1ce4e5b9)
    v=(v^(v>>27))*np.uint64(0x94d049bb133111eb)
    return v^(v>>31)
def hash_fields(raw,extra,name):
    fw=np.rint(np.sign(raw[:,6])*np.expm1(np.abs(raw[:,6]).clip(max=16))).astype(np.int64)
    back=np.nan_to_num(extra[:,0],nan=-2).astype(np.int64)
    if name=='window_pair': fields=[fw,back]
    elif name=='directional_size':
        sizes=np.rint(np.expm1(raw[:,2:4].clip(-1,16))).astype(np.int64)
        fields=[sizes[:,0],sizes[:,1],np.nan_to_num(extra[:,2],nan=-2).astype(np.int64)]
    elif name=='response':
        sizes=np.rint(np.expm1(raw[:,2:4].clip(-1,16))).astype(np.int64)
        fields=[back,sizes[:,1],np.nan_to_num(extra[:,5],nan=-2).astype(np.int64)]
    elif name=='web_response':
        sizes=np.rint(np.expm1(raw[:,2:4].clip(-1,16))).astype(np.int64)
        fields=[sizes[:,0],sizes[:,1],np.clip(np.searchsorted([0,1,256,8192,32768],extra[:,0]),0,5)]
    else:raise ValueError(name)
    k=np.zeros(len(raw),np.uint64)
    for x in fields:k=mix(k^mix(x))
    return k

def key(raw,extra,t,names,method,width):
    k=hash_fields(raw,extra,'directional_size')
    bot=t==names.index('Botnet')
    k[bot]=hash_fields(raw[bot],extra[bot],'window_pair')
    if method=='web_response':
        web=t==names.index('Web Attack')
        k[web]=hash_fields(raw[web],extra[web],'web_response')
    return (k%width).astype(int)

def release(keys,t,y,width,epsilon=.114):
    shape=(8,8,width)
    ids=(t*8+y)*width+keys
    return dict(table=noisy(np.bincount(ids,minlength=np.prod(shape)).reshape(shape),epsilon*(94/114)),
                totals=noisy(np.bincount(y,minlength=8),epsilon*(20/114)))

def corrected(s,t,keys,table,totals,names):
    # Use a lower-bound estimate for each target's mass. Compare against the
    # upper estimate for the alternative so a noisy small cell seldom flips a row.
    sizes=np.maximum(64,totals)
    idx=np.arange(len(t))
    allowed=s.argmax(1)!=names.index('Infiltration')
    alt=s.argmax(1)
    target_count=table[t,t,keys]
    alt_count=table[t,alt,keys]
    pos=np.maximum(.01,target_count-35)/sizes[t]
    neg=np.maximum(1,alt_count+20)/sizes[alt]
    ratio=np.log(pos/neg)
    take=(alt!=t)&allowed&(ratio>0)&(target_count>35)
    # Keep non-benign DoS and scan decisions when the routed service is web.
    web=t==names.index('Web Attack')
    protected=np.isin(alt,[names.index(n) for n in ('DoS','DDoS','PortScan')])
    take &= ~(web&protected)
    out=s.astype(float)
    out[idx[take],t[take]]=s[idx[take],alt[take]]+np.minimum(6,ratio[take])
    return softmax(out,axis=1)

def run(args,epsilon=.114,variants=None):
    root=args.root;root.mkdir(exist_ok=True)
    with np.load(args.data) as d,np.load(args.extra) as a:
        y=d['y_val'].astype(int);yt=d['y_train'].astype(int);names=d['classes'].tolist()
        sel=split_ids(d['source_row_train'])
        mem,non=sample_members(yt,y)
        x=d['x_train']; xc=x[sel]; xe=np.vstack((d['x_val'],x[np.concatenate(mem)]));del x
        zt=a['train']; at=zt[sel]; ae=np.vstack((a['val'],zt[np.concatenate(mem)])); del zt
    # Public port routing is independent of neural logits.
    def target(raw):
        out=np.full(len(raw),names.index('Botnet'))
        for ports,n in [((21,22),'Brute Force'),((80,443),'Web Attack')]:
            out[np.isin(raw[:,0],np.log1p(np.array(ports,float)).astype(np.float32))]=names.index(n)
        return out
    t=target(xc);te=target(xe);codes,widths=encode(xe,False)
    rows=[]
    for seed in net.SEEDS:
        with np.load(args.base/f'common_{seed}.npz') as h,np.load(args.base/f'pairs_{seed}.npz') as p:
            tree=make_tree(dict(h),dict(p),names,widths,False,epsilon)
        with np.load(args.base/f'model_{seed}.npz') as m: s=logits(tree,dict(m),codes)
        for name,width in variants or [('service_256',256),('service_2048',2048),('web_response',2048)]:
            path=root/f'{name}_{seed}.npz'
            if not path.exists():
                if args.verify:raise FileNotFoundError(path)
                with path.with_suffix('.tmp').open('wb') as f:np.savez_compressed(f,**release(key(xc,at,t,names,name,width),t,yt[sel],width,epsilon))
                path.with_suffix('.tmp').replace(path)
            with np.load(path) as tab: prob=corrected(s,te,key(xe,ae,te,names,name,width),tab['table'],tab['totals'],names)
            st,cm=metrics(prob,y,non,names)
            st['BA_other7_pct']=100*np.mean((cm.diagonal()/cm.sum(1))[np.array(names)!='Infiltration'])
            assert cm.sum()==252235 and np.isclose(st['macro_F1'],np.mean(2*cm.diagonal()/(cm.sum(0)+cm.sum(1))))
            rows.append(dict(method=name,seed=seed,**st))
            cf=root/f'confusion_{name}_{seed}.json';doc=dict(classes=names,counts=cm.tolist())
            if args.verify: assert json.loads(cf.read_text())==doc
            else:cf.write_text(json.dumps(doc))
            print(name,seed,round(st['BA_pct'],3),round(st['macro_F1'],3),flush=True)
    f=root/'per_seed.csv'
    if args.verify:
        with f.open() as h: prev=list(csv.DictReader(h))
        assert len(rows)==len(prev) and all(o['method']==r['method'] and all(np.isclose(v,float(o[k])) for k,v in r.items() if k!='method') for o,r in zip(prev,rows))
    else:
        with f.open('w',newline='') as h:
            writer=csv.DictWriter(h,rows[0]);writer.writeheader();writer.writerows(rows)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,default=Path('cic7.npz'));p.add_argument('--extra',type=Path,default=Path('transport.npz'))
    p.add_argument('--base',type=Path,default=Path('base'));p.add_argument('--root',type=Path,default=Path('routed_results'));p.add_argument('--verify',action='store_true')
    with threadpool_limits(limits=1):run(p.parse_args())
