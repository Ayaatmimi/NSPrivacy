"""Non-private XGBoost with the archived grid and inverse-frequency class weights."""
import numpy as np
from xgboost import XGBClassifier
from data import arrays,SEEDS
from data import grid
from score import select_and_score,offsets
def main():
    x,y,vx,vy,xt,yt,names,non,_=arrays()
    x,vx,xt=map(grid,(x,vx,xt))
    data,freq=np.unique(np.column_stack([x,y]),axis=0,return_counts=True)
    xx,yy=data[:,:-1],data[:,-1]
    pri=np.bincount(y)/len(y)
    for seed in SEEDS:
        model=XGBClassifier(n_estimators=150,max_depth=6,learning_rate=.15,tree_method='hist',colsample_bytree=.85,random_state=seed,n_jobs=2)
        model.fit(xx,yy,sample_weight=freq/(8*pri[yy]))
        pv,pt=model.predict_proba(vx),model.predict_proba(xt)
        lp=np.log(pri)
        strengths=['0','-0.25','0.25','0.5','1']
        select_and_score('XGBoost_balanced',float('inf'),seed,((s,offsets(pv,lp,s)) for s in strengths),lambda s:offsets(pt,lp,s),vy,yt,names,non)
if __name__=='__main__':main()
