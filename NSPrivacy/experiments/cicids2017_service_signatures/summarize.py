import csv
from pathlib import Path
from statistics import mean,stdev

def main():
    summary=[];combined=[]
    paths=['previous.csv','results/per_seed.csv','service_results/per_seed.csv','signature_results/per_seed.csv','routed_results/per_seed.csv']
    for path in paths:
        if path == 'previous.csv' and not Path(path).exists():
            continue
        with Path(path).open() as f:r=list(csv.DictReader(f))
        if path=='previous.csv':
            r=[dict(row,method='previous_calibrated') for row in r if row['method']=='calibrated']
        combined.extend(r)
        for name in dict.fromkeys(i['method'] for i in r):
            rows=[i for i in r if i['method']==name]
            assert [int(i['seed']) for i in rows]==[42,123,456,789,1024]
            out=dict(method=name,n_seeds=5)
            for k in rows[0]:
                if k in ('method','seed'):continue
                vals=[float(i[k]) for i in rows];out[k+'_mean']=mean(vals);out[k+'_SD']=stdev(vals)
            summary.append(out)
    for path,rows in [('all_validation_per_seed.csv',combined),('validation_summary.csv',summary)]:
        with open(path,'w',newline='') as f:
            w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
    for r in sorted(summary,key=lambda r:-r['BA_pct_mean']):
        print(r['method'],*[round(r[k],5) for k in ('BA_pct_mean','BA_pct_SD','macro_F1_mean','macro_AUROC_mean','MIA_AUC_mean','BA_other7_pct_mean','Benign_mean','Botnet_mean','Brute Force_mean','Web Attack_mean','Infiltration_mean')])
if __name__=='__main__': main()
