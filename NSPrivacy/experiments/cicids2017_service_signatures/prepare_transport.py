"""Read the train/validation rows in the original seven-field split from weekday CSVs."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

DAYS=('Monday-WorkingHours','Tuesday-WorkingHours','Wednesday-workingHours','Thursday-WorkingHours-Morning-WebAttacks','Thursday-WorkingHours-Afternoon-Infilteration','Friday-WorkingHours-Morning','Friday-WorkingHours-Afternoon-PortScan','Friday-WorkingHours-Afternoon-DDos')
FIELDS=('Init_Win_bytes_backward','min_seg_size_forward','Fwd Packet Length Min','act_data_pkt_fwd','PSH Flag Count','ACK Flag Count','Fwd Packet Length Std','Bwd Packet Length Std','Total Length of Fwd Packets','Total Length of Bwd Packets')
CHECK=('Destination Port','Flow Duration')
def run(data,raw,out):
    paths={p.name.lower():p for p in raw.glob('*.csv')}
    with np.load(data) as d:
        train=d['source_row_train']; val=d['source_row_val']
        row_ids=np.r_[train,val]
        original=np.vstack((d['x_train'][:,:2],d['x_val'][:,:2]))
    order=np.argsort(row_ids)
    ascending=row_ids[order]
    output=np.empty((len(order),len(FIELDS)),np.float32)
    start=0
    seen=0
    for day in DAYS:
        for block in pd.read_csv(paths[(day+'.pcap_ISCX.csv').lower()],usecols=lambda x:x.strip() in (*FIELDS,*CHECK),chunksize=100000,encoding='latin-1'):
            block.columns=block.columns.str.strip()
            stop=start+len(block)
            lo,hi=np.searchsorted(ascending,[start,stop])
            chosen=block.iloc[ascending[lo:hi]-start]
            checked=chosen[list(CHECK)].to_numpy(float)
            transformed=np.where(np.isfinite(checked),np.sign(checked)*np.log1p(np.abs(checked)),-50).astype(np.float32)
            assert np.array_equal(transformed,original[order[lo:hi]]), 'Raw files do not match the saved source-row order'
            output[order[lo:hi]]=chosen[list(FIELDS)].to_numpy(np.float32)
            start=stop
            seen+=hi-lo
    assert seen==len(order)
    np.savez_compressed(out,fields=FIELDS,train=output[:len(train)],val=output[len(train):])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=Path('cic7.npz'));p.add_argument('--raw',type=Path,required=True)
    p.add_argument('--out',type=Path,default=Path('transport.npz'))
    a=p.parse_args();run(a.data,a.raw,a.out)
