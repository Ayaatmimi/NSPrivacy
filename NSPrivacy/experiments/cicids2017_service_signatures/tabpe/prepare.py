"""Prepare the CIC-IDS2017 generator grid and held-out scoring inputs."""
from pathlib import Path
import os
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dependency_distillation import sample_members

def raw_features(x,e):
    more=e[:,[0,2]].astype('f')
    more=np.sign(more)*np.log1p(np.abs(more))
    return np.nan_to_num(np.column_stack([x,more]),nan=-50).astype('f')
def arrays(root):
    with np.load(root / 'paired_study/cic7.npz') as d,np.load(root / 'transport_study/transport.npz') as e,np.load(root / 'table3_matched/extra_test_local.npz') as t:
        y,v,ytest=(d['y_'+s] for s in ('train','val','test'))
        names=d['classes'].tolist()
        mem,non=sample_members(y,ytest)
        x=raw_features(d['x_train'],e['train'])
        val=raw_features(d['x_val'],e['val'])
        evaluate=np.vstack([raw_features(d['x_test'],t['extra']),x[np.concatenate(mem)]])
        return x,y,val,v,evaluate,ytest,names,non,d['source_row_train']
def grid(raw):
    cap=np.log1p([65535,2**32,65535,65535,2**32,2**32,65535,65535,65535])
    return np.rint(63*np.clip(raw/cap,0,1)).astype('uint8')

root = Path(os.environ["TABPE_WORK"]).resolve()
x,y,val,v,test,yt,names,non,_ = arrays(root)
assert (len(x),len(val),len(yt)) == (2017880,252235,252236)
cache = root/"cache"
cache.mkdir(exist_ok=True)
g = grid(x)
rows,counts = [],[]
for k in range(8):
    u,n = np.unique(g[y==k],axis=0,return_counts=True)
    rows.append(np.column_stack([np.full(len(n),k),u]).astype(np.uint8))
    counts.append(n)
np.savez(cache/"train.npz",rows=np.vstack(rows),counts=np.concatenate(counts))
for name,arr in dict(val=grid(val),test=grid(test),v=v,yt=yt,names=names).items():
    np.save(cache/f"{name}.npy",arr)
np.savez(cache/"non.npz",**{str(i):a for i,a in enumerate(non)})
print("unique rows",list(map(len,counts)))
