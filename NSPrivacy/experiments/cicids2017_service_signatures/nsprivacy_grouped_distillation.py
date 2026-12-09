"""NSPrivacy network distilled from four privately estimated class-conditional tables."""
import argparse
import csv
import json
import os
from pathlib import Path
import numpy as np
from scipy.special import softmax, expit
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from threadpoolctl import threadpool_limits

SEEDS = (42, 123, 456, 789, 1024)
FIELDS = ["Destination Port", "Flow Duration", "Fwd Packet Length Max", "Bwd Packet Length Max",
          "Total Fwd Packets", "Total Backward Packets", "Init_Win_bytes_forward"]
STEPS = 1200
BATCH = 192



PORTS = (20,21,22,23,25,53,80,110,135,139,143,443,445,3389,8080)
EDGES = ((1,1000,10000,100000,1000000,10000000,60000000),(1,32,64,128,256,512,1024,1500),
         (1,2,4,8,16,64),(0,1,256,1024,8192,32768,65536))
WIDTHS = (162,100,64,9)


def codes(x):
    # Compare signed-log1p values directly at the float32 images of public edges.
    def bucket(j,edges):
        e = np.log1p(np.array(edges,dtype=float)).astype(np.float32)
        return np.where(x[:,j]==-50,len(e)+1,np.searchsorted(e,x[:,j],side="right"))
    port = x[:,0]
    service = np.where(port == -50, 2, (port >= np.float32(np.log1p(1024))).astype(int))
    for i,p in enumerate(PORTS,3):
        service[port==np.float32(np.log1p(p))] = i
    return np.column_stack((service*9+bucket(1,EDGES[0]),
                            bucket(2,EDGES[1])*10+bucket(3,EDGES[1]),
                            bucket(4,EDGES[2])*8+bucket(5,EDGES[2]),bucket(6,EDGES[3])))


def geometric(shape):
    noise=np.zeros(np.prod(shape),dtype=np.int64)
    active=np.arange(noise.size)
    while len(active):
        active=active[np.frombuffer(os.urandom(2*len(active)),dtype='<u2') < 63695]
        noise[active]+=1
    return noise.reshape(shape)


def evidence(c,tables):
    a=np.stack([table[:,c[:,j]].T for j,table in enumerate(tables)],axis=1)
    a-=a.mean(axis=2,keepdims=True)
    return (a.reshape(-1,32)/5).astype(np.float32), a.sum(1).astype(np.float32)


def draw(tables, rng):
    y=rng.integers(0,8,BATCH)
    c=np.zeros((BATCH,4),dtype=int)
    for j, table in enumerate(tables):
        cdf=np.cumsum(np.exp(table),axis=1)
        cdf[:,-1]=1
        c[:,j]=(rng.random((BATCH,1))>cdf[y]).sum(1)
    x,target=evidence(c,tables)
    return x,y,target


def initialize(rng):
    p = {}
    for name, a, b in [('e1',32,256),('e2',256,128),('e3',128,64),('m1',64,32),('m2',32,64),('h',64,8)]:
        p[name] = (rng.standard_normal((a,b))*np.sqrt(2/a)).astype(np.float32)
        p[name+'b'] = np.zeros(b,np.float32)
        if name.startswith('e'):
            p[name+'s'] = np.ones(b,np.float32)
            p[name+'t'] = np.zeros(b,np.float32)
    return p


def forward(p,x, *, use_mask=True):
    cache = []
    for name in ('e1','e2','e3'):
        h = x @ p[name] + p[name+'b']
        c = h-h.mean(1,keepdims=True)
        inv = 1 / np.sqrt(np.mean(c*c,1,keepdims=True) + 1e-5)
        n = c*inv
        a = np.maximum(n*p[name+'s']+p[name+'t'],0)
        cache.append((name,x,n,inv,a))
        x = a
    m = np.maximum(x@p['m1']+p['m1b'],0)
    gate = expit(m@p['m2']+p['m2b']) if use_mask else np.ones_like(x)
    z = x*gate
    return z@p['h']+p['hb'], (cache,x,m,gate,z)


def gradients(p,x,y,target,rng,design,warm, *, use_mask=True, perturbation=.1, sparse=1e-4):
    clean,(cache,h,m,gate,z) = forward(p,x,use_mask=use_mask)
    r = np.arange(len(y))
    err = softmax(clean,axis=1)
    err[r,y] -= 1
    # Same detached sensitivity-scaled representation perturbation as the lab forward.
    z = z + perturbation*np.abs(err @ p['h'].T)*rng.standard_normal(z.shape,dtype=np.float32)
    student = z@p['h']+p['hb']
    d = softmax(student,axis=1)-softmax(target,axis=1)
    # Regression to centered teacher logits retains the margins on uncertain examples.
    d += 0.15*(student-student.mean(1,keepdims=True)-target)/8
    d /= len(y)
    g = {'h':z.T@d, 'hb':d.sum(0)}
    dz = d@p['h'].T
    dg = dz*h*gate*(1-gate)
    dm = (dg@p['m2'].T)*(m>0)
    if warm:
        g.update(m2=m.T@dg+sparse*np.sign(p['m2']),m2b=dg.sum(0),
                 m1=h.T@dm+sparse*np.sign(p['m1']),m1b=dm.sum(0))
    dh = dz*gate + dm@p['m1'].T + (2*design/len(y))*h
    for name,inputs,n,inv,a in reversed(cache):
        du = dh*(a>0)
        g[name+'s'] = (du*n).sum(0)
        g[name+'t'] = du.sum(0)
        dn = du*p[name+'s']
        dv = (dn-dn.mean(1,keepdims=True)-n*(dn*n).mean(1,keepdims=True))*inv
        g[name] = inputs.T@dv
        g[name+'b'] = dv.sum(0)
        dh = dv@p[name].T
    return g


def fit(tables,seed,draw_batch=draw, *, use_mask=True, perturbation=.1,
        design=1e-3, mask_updates=240, sparse=1e-4, on_step=None):
    rng = np.random.default_rng(seed)
    p = initialize(rng)
    first = {k:np.zeros_like(v) for k,v in p.items()}
    second = {k:np.zeros_like(v) for k,v in p.items()}
    if on_step is not None:
        on_step(0, p)
    for step in range(1,STEPS+1):
        x,y,target = draw_batch(tables,rng)
        g = gradients(p,x,y,target,rng,design*min(1,step/(STEPS*.2)),
                      use_mask and step<=mask_updates, use_mask=use_mask, perturbation=perturbation, sparse=sparse)
        lr = 1e-5 + .5*(1e-3-1e-5)*(1+np.cos(np.pi*step/STEPS))
        for k,v in g.items():
            first[k] *= .9
            first[k] += .1*v
            second[k] *= .999
            second[k] += .001*v*v
            p[k] *= 1-lr*1e-4
            p[k] -= lr*(first[k]/(1-.9**step))/(np.sqrt(second[k]/(1-.999**step))+1e-8)
        if on_step is not None:
            on_step(step, p)
    return p
