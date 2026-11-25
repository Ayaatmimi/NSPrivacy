"""Train or verify the five-seed validation study at epsilon <= 0.114."""
import argparse
import csv
import json
import math
import os
from pathlib import Path

import numpy as np
from scipy.special import softmax
from threadpoolctl import threadpool_limits
from dependency_distillation import (
    CONDITIONAL_CLASSES, Tree, metrics, net, privatize, representation, sample_members, table_counts)
from synthetic_helpers import correct, fit_rule, logits, synthetic_benign

PAIRS=((0,3),(1,2))
ACTIVE={'Botnet','Web Attack','Brute Force'}
LENGTH_EDGES=(1,8,16,24,32,40,48,56,64,80,96,112,128,160,192,224,256,320,384,512,768,1024,1500)
EDGES=np.array([-4.,-2.,-1.,0.,1.,2.,3.,4.,6.,8.,10.])
ZERO=int(np.where(EDGES==0)[0][0])

def geometric(shape,epsilon):
    numerator=math.ceil(65536*math.exp(-epsilon))
    noise=np.zeros(math.prod(shape),dtype=np.int64)
    live=np.arange(len(noise))
    while len(live):
        live=live[np.frombuffer(os.urandom(2*len(live)),dtype='<u2')<numerator]
        noise[live]+=1
    return noise.reshape(shape)

def noisy(counts,epsilon):
    return counts+geometric(counts.shape,epsilon)-geometric(counts.shape,epsilon)

def encode(x,fine):
    c,widths=representation(x,'expanded')
    if not fine: return c,widths
    edges=np.log1p(np.asarray(LENGTH_EDGES,dtype=float)).astype(np.float32)
    width=len(edges)+2
    def bins(column):
        return np.where(column==-50,len(edges)+1,np.searchsorted(edges,column,side='right'))
    c[:,1]=width*bins(x[:,2])+bins(x[:,3])
    return c,(widths[0],width**2,widths[2],widths[3])

def split_ids(ids):
    x=np.asarray(ids,dtype=np.uint64)+np.uint64(0x9e3779b97f4a7c15)
    x=(x^(x>>30))*np.uint64(0xbf58476d1ce4e5b9)
    x=(x^(x>>27))*np.uint64(0x94d049bb133111eb)
    return ((x^(x>>31))%3)==0

def release_pairs(train,y,names,widths,epsilon=.114):
    tables={}
    for name in sorted(ACTIVE):
        label=names.index(name)
        c=train[y==label]
        for a,b in PAIRS:
            shape=(widths[a],widths[b])
            raw=np.bincount(c[:,a]*shape[1]+c[:,b],minlength=math.prod(shape)).reshape(shape)
            tables[f'{label}_{a}_{b}']=noisy(raw,epsilon/2)
    return tables

def make_tree(common,pairs,names,widths,adaptive,epsilon=.114):
    tables=dict(common)
    scale=1/math.log(65536/math.ceil(65536*math.exp(-epsilon/2)))
    for label,name in enumerate(names):
        if name in CONDITIONAL_CLASSES: continue
        for a,b in PAIRS:
            shape=(widths[a],widths[b])
            joint=np.zeros(shape)
            if name in ACTIVE:
                raw=pairs[f'{label}_{a}_{b}']
                joint=np.maximum(0,raw-scale*np.log(raw.size))
                if adaptive:
                    axes=[]
                    for axis in (1,0):
                        width=shape[1-axis]
                        bound=scale*np.sqrt(2*shape[axis])*np.sqrt(2*np.log(width))
                        activity=joint.sum(axis=axis)+np.maximum(0,raw.sum(axis=axis)-bound)+scale/width
                        axes.append(activity/activity.sum())
                    prior=.90*np.outer(*axes)+.10/raw.size
                    joint=np.maximum(0,raw+scale*np.log(prior))
            na=joint.sum(axis=1)
            nb=joint.sum(axis=0)
            pa=(na+scale/shape[0])/(na.sum()+scale)
            pb=(nb+scale/shape[1])/(nb.sum()+scale)
            conditional=joint+2*scale*pb[None,:]
            tables[f't_{label}_{a}']=np.log(pa[None,:])
            tables[f't_{label}_{b}']=np.log(conditional/conditional.sum(1,keepdims=True))
    return Tree(tables)
