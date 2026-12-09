"""Shared fixed feature maps. Run in the prepared CIC-IDS2017 work directory."""
from pathlib import Path
import sys
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=Path.cwd()
OUT=ROOT/'baseline_results'
OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(HERE.parent))
from dependency_distillation import sample_members, metrics
from nsprivacy_grouped_distillation import PORTS
SEEDS=(42,123,456,789,1024)
def raw_features(x,e):
    more=e[:,[0,2]].astype('f')
    more=np.sign(more)*np.log1p(np.abs(more))
    return np.nan_to_num(np.column_stack([x,more]),nan=-50).astype('f')
def arrays():
    with np.load('paired_study/cic7.npz') as d,np.load('transport_study/transport.npz') as e,np.load('table3_matched/extra_test_local.npz') as t:
        y,v,ytest=(d['y_'+s] for s in ('train','val','test'))
        names=d['classes'].tolist()
        mem,non=sample_members(y,ytest)
        x=raw_features(d['x_train'],e['train'])
        val=raw_features(d['x_val'],e['val'])
        evaluate=np.vstack([raw_features(d['x_test'],t['extra']),x[np.concatenate(mem)]])
        return x,y,val,v,evaluate,ytest,names,non,d['source_row_train']
def integer(x):
    return np.rint(np.sign(x)*np.expm1(np.abs(x).clip(0,23))).astype(np.int64)
def neural(x):
    cap=np.log1p([65535,2**32,65535,65535,2**32,2**32,65535,65535,65535]).astype('f')
    port=integer(x[:,0])
    groups=[(x/cap).clip(-1,1),np.column_stack([port==p for p in PORTS])]
    for j in (2,3,4,5,6,7,8):
        groups.append(np.column_stack([x[:,j]<0,x[:,j]==0]))
    return np.column_stack(groups).astype('f')
def categories(x):
    # Public groups for a general class-conditional histogram and for auxiliary PATE queries.
    z=integer(x)
    port=np.where(z[:,0]<1024,0,1)
    for k,p in enumerate(PORTS,2):port[z[:,0]==p]=k
    groups=[port]
    bounds=[[0,1,4,16,64,256,1024,4000,16000,64000,256000,1000000,4000000,16000000,60000000],
            [0,1,8,16,32,48,64,96,128,192,256,384,512,768,1024,1500],
            [0,1,8,16,32,48,64,96,128,192,256,384,512,768,1024,1500],
            [0,1,2,3,4,8,16,32,64,128],[0,1,2,3,4,8,16,32,64,128],
            [-1,0,1,256,1024,4096,8192,16384,32768,65535],[-1,0,1,256,1024,4096,8192,16384,32768,65535],
            [0,1,8,16,32,48,64,96,128,192,256,384,512,768,1024,1500]]
    groups+=[np.searchsorted(b,z[:,i],side='right') for i,b in enumerate(bounds,1)]
    return np.column_stack(groups).astype('int16'),[2+len(PORTS),*[1+len(b) for b in bounds]]


def grid(raw):
    cap=np.log1p([65535,2**32,65535,65535,2**32,2**32,65535,65535,65535])
    return np.rint(63*np.clip(raw/cap,0,1)).astype('uint8')
