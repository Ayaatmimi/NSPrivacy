import sys
import numpy as np
from data import arrays, neural, SEEDS, OUT
import optimizer as opt
from score import select_and_score,offsets
import argparse
parser = argparse.ArgumentParser(description="Fit or rescore one CIC-IDS2017 baseline.")
parser.add_argument("method", choices=("DP-SGD", "Adaptive DP-SGD", "Auto-S", "DP-RandP adaptation",
                                       "DPSUR adaptation", "DiSK", "Standard MLP"))
method = parser.parse_args().method
x,y,val,v,test,yt,names,non,_=arrays()
x,val,test=map(neural,(x,val,test))
for eps in ([float('inf')] if method=='Standard MLP' else [1.,.114]):
    count_eps=.05*eps
    sigma,spent=(0.,float('inf')) if np.isinf(eps) else opt.sigma_for(eps-count_eps,opt.STEPS*(2 if method=='DPSUR adaptation' else 1))
    for seed in SEEDS:
        label=method.replace(' ','_')
        f=OUT/f'{label}_{eps}_{seed}.npz'
        if not f.exists():
            count=np.bincount(y,minlength=8).astype(float)
            if np.isfinite(eps):
                count+=np.random.default_rng().laplace(0,1/count_eps,8)
            count=np.maximum(count,1)
            prior=(count/count.sum()).astype('f')
            params,ac=opt.fit(x,y,seed,eps,method,sigma,prior)
            np.savez_compressed(f,w=params[0],v=params[1],prior=prior,accepted=ac)
        with np.load(f) as ck: params=[ck['w'],ck['v']];prior=ck['prior']
        pv=opt.forward(val,params)[1].astype(float);pt=opt.forward(test,params)[1].astype(float)
        lp=np.log(prior)
        grid=['0','-0.25','-0.5','0.25','0.5','1']
        select_and_score(label,eps,seed,((s,offsets(pv,lp,s)) for s in grid),lambda s:offsets(pt,lp,s),v,yt,names,non,dict(sigma=sigma,count_budget=None if np.isinf(eps) else count_eps,steps=opt.STEPS))
