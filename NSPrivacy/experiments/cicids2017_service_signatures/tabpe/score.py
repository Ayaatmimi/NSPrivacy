import json
import numpy as np
from scipy.special import softmax
from dependency_distillation import metrics
OUT = None  # Set by the evaluator before scoring.

def select_and_score(label,eps,seed,choices,eval_predict,y_val,y_test,names,non,extra=None):
    # All candidate score functions for one fit use the same released state.
    vals=[]
    for tag,p in choices:
        pred=p.argmax(1)
        rec=np.bincount(y_val[pred==y_val],minlength=8)/np.bincount(y_val,minlength=8)
        vals.append((tag,100*rec.mean()))
    selected=max(vals,key=lambda pair:pair[1])[0]
    p=eval_predict(selected).astype('float64')
    p/=p.sum(axis=1,keepdims=True)
    scores,cm=metrics(p,y_test,non,names)
    key=f'{label}_{eps}_{seed}'
    record=dict(method=label,epsilon=eps if np.isfinite(eps) else "inf",seed=seed,choice=selected,validation=dict(vals),**scores,
                PUE_LB=.4*(scores['BA_pct']/100+1-2*abs(scores['MIA_AUC']-.5)),classes=names,cm=cm.tolist(),**(extra or {}))
    (OUT/(key+'.json')).write_text(json.dumps(record,allow_nan=False))
    print(key,round(max(dict(vals).values()),2),round(scores['BA_pct'],2),flush=True)
def offsets(p,logprior,strength):
    return softmax(np.log(np.maximum(p,1e-30))+float(strength)*logprior,axis=1)
