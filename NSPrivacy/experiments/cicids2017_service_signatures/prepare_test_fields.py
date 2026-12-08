"""Recover held-out transport fields in the archived test order."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from prepare_transport import CHECK,FIELDS,DAYS

def main(raw):
    paths={p.name.lower():p for p in raw.glob("*.csv")}
    with np.load("paired_study/cic7.npz") as d:
        ids,features = d["source_row_test"],d["x_test"]
    order=np.argsort(ids)
    sorted_ids=ids[order]
    extra=np.empty((len(ids),len(FIELDS)),np.float32)
    start=seen=0
    for day in DAYS:
        for chunk in pd.read_csv(paths[(day+".pcap_ISCX.csv").lower()],encoding="latin-1",
                                 chunksize=100000,usecols=lambda c:c.strip() in (*CHECK,*FIELDS)):
            chunk.columns=chunk.columns.str.strip()
            stop=start+len(chunk)
            lo,hi=np.searchsorted(sorted_ids,[start,stop])
            part=chunk.iloc[sorted_ids[lo:hi]-start]
            dest=order[lo:hi]
            vals=part[list(CHECK)].to_numpy(float)
            transformed=np.where(np.isfinite(vals),np.sign(vals)*np.log1p(np.abs(vals)),-50).astype(np.float32)
            np.testing.assert_array_equal(features[dest,:2],transformed)
            extra[dest]=part[list(FIELDS)].to_numpy(np.float32)
            seen+=hi-lo
            start=stop
    assert seen==len(ids)
    np.savez_compressed("table3_matched/extra_test_local.npz",extra=extra)

if __name__=="__main__": main(Path(sys.argv[1]))
