"""Apply the archived validation selection and test scorer to each saved synthetic table."""
import sys
from pathlib import Path
import os
import numpy as np
from sklearn.ensemble import RandomForestClassifier

root = Path(os.environ["TABPE_WORK"]).resolve()
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import score
from score import offsets,select_and_score
score.OUT = root/"outputs"
cache = root/"cache"
def load(key): return np.load(cache/f"{key}.npy",mmap_mode="r")
def evaluate(eps,seed):
    folder = root/"outputs"
    synth=np.load(folder/f"synth_{eps}_{seed}.npz")
    rf=RandomForestClassifier(n_estimators=150,random_state=seed,n_jobs=1)
    rf.fit(synth["x"],synth["y"])
    val=rf.predict_proba(load("val"))
    test=rf.predict_proba(load("test"))
    prior=np.log(np.maximum(val.mean(axis=0),1e-12))
    strengths=["0","-0.25","-0.5","-0.75","-1","0.25"]
    non=np.load(cache/"non.npz")
    select_and_score("DPSDA_TabPE_RF",eps,seed,
                     ((s,offsets(val,prior,s)) for s in strengths),
                     lambda s: offsets(test,prior,s),load("v"),load("yt"),
                     load("names").tolist(),[non["0"],non["1"]],
                     dict(synthetic_per_class=125,noise_multiplier=float(synth["sigma"])))
if __name__=="__main__": evaluate(float(sys.argv[1]),int(sys.argv[2]))
