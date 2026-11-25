"""Calibrate two close decisions on synthetic benign traffic from private tables."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from scipy.special import softmax
from threadpoolctl import threadpool_limits
import nsprivacy_grouped_distillation as net
from dependency_distillation import Tree, PARENTS, representation, sample_members, metrics

def synthetic_benign(tree,label,count,rng):
    c=np.zeros((count,4),dtype=int)
    for j,parent in enumerate(PARENTS):
        cdf=tree.cdfs[f't_{label}_{j}']
        row=c[:,parent] if len(cdf)>1 else np.zeros(count,dtype=int)
        u=rng.random(count)
        for k in np.unique(row):
            ids=row==k
            c[ids,j]=np.searchsorted(cdf[k],u[ids])
    return c

def logits(tree,weights,codes):
    return np.concatenate([net.forward(weights,tree.evidence(block)[0])[0] for block in np.array_split(codes,1+len(codes)//2048)])

def fit_rule(scores,benign,targets):
    eligible=scores.argmax(1)==benign
    limits=[]
    for target in targets:
        margin=scores[:,benign]-scores[:,target]
        order=np.sort(margin[eligible])
        # Strict cutoff below ensures ties do not exceed the empirical 1% allowance.
        index=min(int(.01*len(scores)),len(order)-1)
        limits.append(float(np.clip(order[index],0,np.log(16))) if len(order) else 0.)
    return limits

def correct(scores,benign,targets,limits):
    result=scores.astype(np.float64)
    eligible=np.flatnonzero(scores.argmax(1)==benign)
    for target,limit in zip(targets,limits):
        margin=scores[eligible,benign]-scores[eligible,target]
        subset=eligible[margin<limit]
        result[subset,target]+=limit
    return result
