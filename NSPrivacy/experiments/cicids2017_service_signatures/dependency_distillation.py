"""Fit and audit a class-conditional private tree on the prepared seven-feature split."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from scipy.special import softmax
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
import nsprivacy_grouped_distillation as net
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation import output_membership_attack

# Root service-duration, lengths conditioned on service-duration, counts on lengths,
# window on service-duration. For sparse classes use four independent marginal tables.
PARENTS = (-1, 0, 1, 0)
CONDITIONAL_CLASSES = {'Benign','DDoS','DoS','PortScan'}

# Public cutoffs fixed before evaluating the expanded representation.
WINDOW_EDGES = sorted({0, 1, 65536} | {2**k + d for k in range(4,17) for d in (-1,0)}
                      | {1460*k for k in (2,4,8,10,16,20,32,44)})
DURATION_EDGES = (1,4,16,64,256,1000,4000,16000,64000,256000,1000000,4000000,
                  16000000,60000000)
def representation(x, resolution):
    c = net.codes(x)
    if resolution == 'standard':
        return c, net.WIDTHS
    def bucket(column, limits):
        edges = np.log1p(np.asarray(limits,dtype=np.float64)).astype(np.float32)
        return np.where(column == -50,len(edges)+1,np.searchsorted(edges,column,side='right'))
    dur_width = len(DURATION_EDGES)+2
    c[:,0] = (c[:,0]//9)*dur_width + bucket(x[:,1],DURATION_EDGES)
    c[:,3] = bucket(x[:,6],WINDOW_EDGES)
    return c, (18*dur_width,100,64,len(WINDOW_EDGES)+2)

def table_counts(c, y, names, widths):
    result = {}
    for label, name in enumerate(names):
        features = c[y == label]
        for j, width in enumerate(widths):
            parent = PARENTS[j] if name in CONDITIONAL_CLASSES else -1
            height = widths[parent] if parent >= 0 else 1
            cells = features[:,j].copy()
            if parent >= 0:
                cells += width * features[:,parent]
            result[f't_{label}_{j}'] = np.bincount(cells, minlength=height*width).reshape(height,width)
    return result

def privatize(counts, noise=net.geometric):
    tables = {}
    for k, counts_j in counts.items():
        noisy = counts_j + noise(counts_j.shape) - noise(counts_j.shape)
        if noisy.shape[0] == 1:
            freq = np.maximum(0,noisy)+1.
        else:
            width = noisy.shape[1]
            marginal = np.maximum(0,noisy.sum(axis=0)) + 1.
            marginal /= marginal.sum()
            # Suppress low counts near the geometric noise floor and back off
            # sparse conditional rows towards the common marginal.
            freq = np.maximum(0,noisy-8.) + (4*width)*marginal
        tables[k] = np.log(freq/freq.sum(axis=1,keepdims=True))
    return tables

class Tree:
    def __init__(self, tables):
        self.tables = tables
        self.cdfs = {k: np.cumsum(np.exp(t),axis=1) for k,t in tables.items()}
        for cdf in self.cdfs.values():
            cdf[:,-1] = 1.

    def evidence(self,c):
        features = np.empty((len(c),4,8),dtype=np.float32)
        for j,parent in enumerate(PARENTS):
            for label in range(8):
                t = self.tables[f't_{label}_{j}']
                row = c[:,parent] if len(t)>1 else 0
                features[:,j,label] = t[row,c[:,j]]
        features -= features.mean(axis=2,keepdims=True)
        return features.reshape(-1,32)/5, features.sum(1)

    def draw(self, rng):
        y = rng.integers(0,8,net.BATCH)
        c = np.empty((len(y),4),dtype=int)
        for j,parent in enumerate(PARENTS):
            for label in range(8):
                use = y==label
                cdf = self.cdfs[f't_{label}_{j}']
                row = c[use,parent] if len(cdf)>1 else 0
                c[use,j] = (rng.random((use.sum(),1)) > cdf[row]).sum(1)
        inputs, target = self.evidence(c)
        return inputs,y,target

def sample_members(yt,yv):
    folds=list(StratifiedKFold(2,shuffle=True,random_state=42).split(yv,yv))
    rng=np.random.default_rng(314159)
    non=[rng.choice(check,min(10000,len(check)),replace=False) for _,check in folds]
    members=[np.empty(len(idx),dtype=int) for idx in non]
    for label in np.unique(yv):
        pos=[np.flatnonzero(yv[idx]==label) for idx in non]
        selected=rng.choice(np.flatnonzero(yt==label),sum(map(len,pos)),replace=False)
        start=0
        for out,i in zip(members,pos):
            out[i]=selected[start:start+len(i)]
            start+=len(i)
    return members,non

def metrics(scores,y,non,names):
    val = scores[:len(y)]
    cm = confusion_matrix(y,val.argmax(1),labels=np.arange(8))
    recall = cm.diagonal()/cm.sum(1)
    mia=[]
    offset=len(y)
    for ids in non:
        mia.append(output_membership_attack(scores[offset:offset+len(ids)],scores[ids])['mia_auc'])
        offset+=len(ids)
    return dict(BA_pct=100*recall.mean(), macro_F1=f1_score(y,val.argmax(1),average='macro'),
                macro_AUROC=roc_auc_score(y,val,average='macro',multi_class='ovr'),
                MIA_AUC=float(np.mean(mia)), **dict(zip(names,100*recall))), cm
