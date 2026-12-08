"""Run pinned DPSDA PE with the Table III CIC-IDS2017 feature grid."""
import argparse
from pathlib import Path
import os
import sys
import numpy as np
import pandas as pd

ROOT = Path(os.environ["TABPE_WORK"]).resolve()
sys.path.insert(0,str(ROOT/"runtime"))
from pe.api import TabularAPI
from pe.constant.data import TABULAR_DATA_COLUMN_NAME as FEATURES, LABEL_ID_COLUMN_NAME as LABEL
from pe.constant.data import CLEAN_HISTOGRAM_COLUMN_NAME as CLEAN, VARIATION_API_FOLD_ID_COLUMN_NAME as FOLD
from pe.data import Data, TabularColumnType
from pe.dp import Gaussian
from pe.embedding import TabularEmbedding
from pe.histogram import NearestNeighbors
from pe.population import CompositePopulation, PEPopulation
from pe.runner import PE

pd.options.mode.copy_on_write = True
COLS = [f"f{i}" for i in range(9)]
INFO = {c:dict(type=TabularColumnType.FLOAT,min=0,max=63) for c in COLS}
META = dict(cat_columns=[],int_columns=[],float_columns=COLS,feature_columns=COLS,
            label_info=[dict(name=str(i)) for i in range(8)])

class CompressedSearch(NearestNeighbors):
    """Search coincident private grid points once, then restore each record's vote."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.original_search = self._search
        self._search = self.search_and_expand

    def search_and_expand(self, **kwargs):
        _, ids = self.original_search(**kwargs)
        return None, np.repeat(ids, self.counts, axis=0)

    def compute_histogram(self, priv_data, syn_data):
        self.counts = priv_data.data_frame["multiplicity"].to_numpy()
        return super().compute_histogram(priv_data, syn_data)

class PrivateNoiseStream(Gaussian):
    """Separate upstream Gaussian draws from the public trial seed."""
    def __init__(self):
        self.private_rng = np.random.RandomState()

    def add_noise(self, syn_data):
        public = np.random.get_state()
        np.random.set_state(self.private_rng.get_state())
        try:
            return super().add_noise(syn_data)
        finally:
            self.private_rng.set_state(np.random.get_state())
            np.random.set_state(public)

def frame(x, y, n):
    return Data(pd.DataFrame({FEATURES:list(map(tuple,x)),LABEL:y,"multiplicity":n}),META)

def verify_search():
    rng = np.random.default_rng(901)
    x = rng.integers(0,64,(300,9))
    counts = rng.integers(1,12,len(x))
    s = np.vstack([x[:12],x[:12],rng.integers(0,64,(101,9))])
    y = np.zeros(len(s),dtype=int)
    args = dict(embedding=TabularEmbedding(INFO),mode="L2",lookahead_degree=0,backend="sklearn")
    full = np.repeat(x,counts,axis=0)
    _, a = NearestNeighbors(**args).compute_histogram(frame(full,0,1),frame(s,y,1))
    _, b = CompressedSearch(**args).compute_histogram(frame(x,0,counts),frame(s,y,1))
    assert np.array_equal(a.data_frame[CLEAN],b.data_frame[CLEAN])
    assert a.data_frame[CLEAN].sum() == len(full)
    print("Exact histogram match for",len(full),"votes, including tied candidates.",flush=True)

def generate(epsilon,seed):
    from pe.logging import execution_logger
    import logging
    execution_logger.setLevel(logging.INFO)
    handler = logging.StreamHandler()
    handler.addFilter(lambda r: r.getMessage().startswith("PE iteration"))
    execution_logger.addHandler(handler)
    if (ROOT / "outputs" / f"synth_{epsilon}_{seed}.npz").exists():
        raise FileExistsError("This fit already has a synthetic table. Select a new work directory for fresh noise.")
    train = np.load(ROOT/"cache/train.npz")
    r,n = train["rows"],train["counts"]
    assert n.sum() == 2017880
    private = frame(r[:,1:].astype(float),r[:,0],n)
    api = TabularAPI(INFO,mutation_rate_init=.5,mutation_rate_final=.01,decay_type="polynomial",gamma=.2,num_iterations=30)
    early = PEPopulation(api,initial_variation_api_fold=0,next_variation_api_fold=1,keep_selected=False,selection_mode="sample",histogram_threshold=0)
    late = PEPopulation(api,initial_variation_api_fold=3,next_variation_api_fold=3,keep_selected=True,selection_mode="rank")
    histogram = CompressedSearch(embedding=TabularEmbedding(INFO),mode="L2",lookahead_degree=0,backend="sklearn")
    dp = PrivateNoiseStream()
    np.random.seed(seed)
    runner = PE(private,CompositePopulation([early]*5+[late]*25),histogram,dp=dp)
    result = runner.run(num_samples_schedule=[1000]*30,delta=1e-5,epsilon=epsilon,
                        save_checkpoint=False,fraction_per_label_id=[1]*8)
    table = result.data_frame.loc[result.data_frame[FOLD]==-1]
    labels = table[LABEL].to_numpy(int)
    assert np.array_equal(np.bincount(labels),np.full(8,125))
    x = np.array(table[FEATURES].tolist(),float)
    assert x.shape == (1000,9) and np.isfinite(x).all() and x.min()>=0 and x.max()<=63
    dest = ROOT/"outputs"
    dest.mkdir(exist_ok=True)
    np.savez_compressed(dest/f"synth_{epsilon}_{seed}.npz",x=x,y=labels,sigma=dp._noise_multiplier)
    print("saved",epsilon,seed,flush=True)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    p.add_argument("epsilon",type=float,nargs="?")
    p.add_argument("seed",type=int,nargs="?")
    a=p.parse_args()
    if a.check: verify_search()
    else: generate(a.epsilon,a.seed)
