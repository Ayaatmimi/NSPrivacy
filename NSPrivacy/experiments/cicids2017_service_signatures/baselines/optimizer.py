"""Fresh compact-encoder comparison; distinct from the historical 100-epoch protocol."""
import argparse, importlib.util, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.optimize import brentq
from threadpoolctl import threadpool_limits


Q=0.0005
B=1000
STEPS=4096
DELTA=1e-5
ORDERS=[2,3,4,5,6,8,10,12,16,20,24,32,48,64,80,96,128,160,192,256,384,512]
def sigma_for(target,iterations):
    path=Path(__file__).resolve().parent/'vendor'/'opacus_rdp.py'
    spec=importlib.util.spec_from_file_location('rdp_source',path)
    acc=importlib.util.module_from_spec(spec);spec.loader.exec_module(acc)
    def eps(s):
        r=acc.compute_rdp(q=Q,noise_multiplier=s,steps=iterations,orders=ORDERS)
        return acc.get_privacy_spent(orders=ORDERS,rdp=r,delta=DELTA)[0]
    s=brentq(lambda s:eps(s)-target,.2,50)*(1+1e-9)
    assert eps(s)<=target
    return s,eps(s)
def training_features(x):
    return (x.astype(np.float32)/31.5-1)
def initialize(dim,rng):
    w=rng.normal(0,np.sqrt(2/dim),(dim+1,32)).astype('f')
    v=rng.normal(0,np.sqrt(1/32),(33,8)).astype('f')
    w[-1]=0;v[-1]=0
    return [w,v]
def forward(x,params):
    w,v=params;h=np.maximum(x@w[:-1]+w[-1],0)
    return h,softmax(h@v[:-1]+v[-1],axis=1)
def grad(x,y,params,bound,method,head_only=False,prior=None):
    h,p=forward(x,params)
    if prior is not None:
        p *= prior[None, :]
        p /= p.sum(axis=1, keepdims=True)
    p[np.arange(len(y)),y]-=1
    d=(p@params[1][:-1].T)*(h>0)
    if head_only: d.fill(0)
    # Frobenius norm of each record's two outer-product weight gradients and biases.
    norm=np.sqrt((1+(x*x).sum(1))*(d*d).sum(1)+(1+(h*h).sum(1))*(p*p).sum(1))
    if method=='Auto-S': coef=1/(norm+.01)
    elif method=="Standard MLP": coef=np.ones(len(p))
    else: coef=np.minimum(1,bound/np.maximum(norm,1e-12))
    d*=coef[:,None];p*=coef[:,None]
    return [np.vstack((x.T@d,d.sum(0))),np.vstack((h.T@p,p.sum(0)))],int((norm<=bound).sum())
def sample(rng,n):
    return rng.choice(n,size=rng.binomial(n,Q),replace=False)
def pretrain_prior(params,seed):
    # Tabular random-process analogue. Views share a public latent Gaussian factor
    # draw, with independent coordinate jitter. An InfoNCE objective trains the encoder.
    rng=np.random.default_rng(seed+731)
    w=params[0]
    basis=rng.normal(size=(4,w.shape[0]-1)).astype('f')
    for _ in range(350):
        common=np.tanh(rng.normal(size=(96,4))@basis).astype('f')
        views=[np.clip(common+.12*rng.normal(size=common.shape),-1,1).astype('f') for i in range(2)]
        h=[np.maximum(v@w[:-1]+w[-1],0) for v in views]
        norms=[np.sqrt((v*v).sum(1,keepdims=True)+1e-7) for v in h]
        z=[a/n for a,n in zip(h,norms)]
        scores=z[0]@z[1].T/.2
        err=(softmax(scores,axis=1)+softmax(scores,axis=0))/2
        err[np.diag_indices(len(err))]-=1
        dh=[err@z[1]/(.2*len(err)),err.T@z[0]/(.2*len(err))]
        for i in range(2):
            dh[i]=((dh[i]-z[i]*(z[i]*dh[i]).sum(1,keepdims=True))/norms[i])*(h[i]>0)
        w-=.04*sum(np.vstack((v.T@a,a.sum(0))) for v,a in zip(views,dh))
    return params

def fit(x,y,seed,eps,method,sigma,prior):
    params=initialize(x.shape[1],np.random.default_rng(seed))
    if method=="DP-RandP adaptation": params=pretrain_prior(params,seed)
    secret=np.random.default_rng()
    velocity=[np.zeros_like(w) for w in params]
    second=[w.copy() for w in velocity];first=[w.copy() for w in velocity]
    change=[w.copy() for w in velocity];bound=1.;accepted=0
    for step in range(STEPS):
        ids=sample(secret,len(y))
        # kappa=2/3, gamma=1/2 yields coefficient 1 on shifted gradient in DiSK Alg. 3.
        point=[w+.5*d for w,d in zip(params,change)] if method=='DiSK' else params
        head_only=method=="DP-RandP adaptation" and step<STEPS//2
        g,num=grad(x[ids],y[ids],point,bound,method,head_only,prior)
        # For adaptive clipping, release the joint vector (gradient/C, indicator)
        # at L2 sensitivity sqrt(2) under add/remove adjacency, using one sample.
        scale=sigma*(np.sqrt(2) if method=='Adaptive DP-SGD' else 1)
        private=[((a+secret.normal(0,scale*bound,a.shape))/B).astype('f') for a in g]
        if head_only: private[0].fill(0)
        if method=='Adaptive DP-SGD':
            frac=(num+secret.normal(0,scale))/B
            bound=float(np.clip(bound*np.exp(np.clip(.01*(.5-frac),-1,1)),.05,10))
        if method=='DiSK':
            velocity=private if step==0 else [(v+2*p)/3 for v,p in zip(velocity,private)]
            private=velocity
        # Advance Adam moments only upon acceptance.
        first_next=[.9*m+.1*g for m,g in zip(first,private)]
        second_next=[.999*v+.001*g*g for v,g in zip(second,private)]
        t=accepted+1
        delta=[-.005*((m/(1-.9**t))/(np.sqrt(v/(1-.999**t))+1e-8)+.001*w)
               for m,v,w in zip(first_next,second_next,params)]
        if method=="DP-RandP adaptation" and step<STEPS//2: delta[0]=np.zeros_like(delta[0])
        proposal=[w+d for w,d in zip(params,delta)]
        if method=='DPSUR adaptation':
            vi=sample(secret,len(y))
            a=forward(x[vi],params)[1];b=forward(x[vi],proposal)[1]
            a *= prior
            a /= a.sum(axis=1,keepdims=True)
            b *= prior
            b /= b.sum(axis=1,keepdims=True)
            labels=y[vi]
            lossdiff=(np.log(a[np.arange(len(vi)),labels].clip(1e-12))-np.log(b[np.arange(len(vi)),labels].clip(1e-12))).sum()/B
            cv=.001
            if np.clip(lossdiff,-cv,cv)+secret.normal(0,2*cv*sigma)>=-cv:continue
        params=proposal;change=delta;first=first_next;second=second_next;accepted+=1
    return params,accepted
