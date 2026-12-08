"""Compare nearest-neighbor votes for every training flow against duplicate compression."""
from pathlib import Path
import os
import sys
import numpy as np
root=Path(os.environ["TABPE_WORK"]).resolve()
sys.path.insert(0,str(root/"runtime"))
from pe.histogram.nearest_neighbor_backend.sklearn import search

rng=np.random.default_rng(710)
z=np.load(root/"cache/train.npz")
total=0
for label in range(8):
    mask=z["rows"][:,0]==label
    x=(z["rows"][mask,1:].astype(float)/63).astype(np.float32)
    count=z["counts"][mask]
    cand=rng.random((500,9)).astype(np.float32)
    cand[-25:]=cand[:25]
    _,ids=search(cand,x,1,"L2")
    compressed=np.bincount(ids.ravel(),weights=count,minlength=len(cand))
    full=np.repeat(x,count,axis=0)
    plain=np.zeros(len(cand),dtype=np.int64)
    for start in range(0,len(full),20000):
        _,j=search(cand,full[start:start+20000],1,"L2")
        plain+=np.bincount(j.ravel(),minlength=len(cand))
    np.testing.assert_array_equal(plain,compressed)
    total+=len(full)
assert total==2017880
print("Passed: exact agreement for all eight histogram vectors on",total,"training flows with 500 candidates per class.")
