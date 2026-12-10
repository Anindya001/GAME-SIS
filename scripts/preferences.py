"""Re-solve the departmental game under alternative ordinal preferences."""
from pathlib import Path
import numpy as np
import pandas as pd
import physical_model as pm
import solve
from compute_physics import SM
from governance import sequential
from threshold import build_menu

ROOT = Path(__file__).resolve().parents[1]
RULES = [("lexicographic",None),("hours only",0.),("weighted 25% cost",.25),
         ("weighted 50% cost",.5),("weighted 75% cost",.75),("cost only",1.)]

def select(feasible,cost,weight):
    if weight is None:
        return sequential(feasible,cost)
    money=cost["vals"]/pm.CAP
    hours=cost["hrs"]/pm.HOURS
    hours[...,2]=np.maximum(hours[...,2],cost["review"]/solve.QH_CAP)
    score=weight*money+(1-weight)*hours
    return sequential(feasible,{**cost, "B":score})

def study():
    d,o,arches,_,worst,costs,gates=build_menu()
    band=pd.read_csv(ROOT/"data"/"coupled_bands.csv")
    rows=compare(d,o,arches,worst,costs,gates,pm.TARGETS[:-1])
    coupled_rows=compare(d,o,arches,worst,costs,gates,(1e-3,1e-4,1e-5),band)
    columns="target preference budget architecture design operations qualification lambda partial_months cost premium_pct peak_pct"
    for name,values in [("preferences",rows),("preferences_coupled",coupled_rows)]:
        pd.DataFrame(values,columns=columns.split()).to_csv(ROOT/"data"/f"{name}.csv",index=False)


def compare(d,o,arches,worst,costs,gates,targets,band=None):
    rows=[]
    for p in targets:
        masks={}
        for a in arches:
            pfd=worst[a][:,:,SM["pfd"]].copy()
            if band is not None:
                records=band[band.target.eq(p)&band.architecture.eq(pm.name(a))]
                pfd[records.design_idx,records.operation_idx]=records.coupled
            masks[a]=gates[a]&(pfd[:,:,None]<=.9*p)
        masks={a:f for a,f in masks.items() if f.any()}
        a0,x0=solve.global_pick(masks,costs)
        W0=costs[a0]["W"][x0]
        cap={a:f&(costs[a]["W"]<=1.1*W0+1e-7) for a,f in masks.items()}
        for rule,w in RULES:
            for budget, fs in [("final",masks),("binding",cap)]:
                indexes=[(a,select(f,costs[a],w)) for a,f in fs.items() if f.any()]
                def key(choice):
                    a,x=choice
                    metric=costs[a]
                    keys=[metric[k][x] for k in ("peak","bsum","W")]
                    return keys if budget=="binding" else keys[-1:]+keys[:-1]
                a,x=min(indexes,key=key)
                cost=costs[a]["W"][x]
                rows.append((p,rule,budget,pm.name(a),*x,d[x[0],0],o[x[1],2],cost,
                             100*(cost/W0-1),100*costs[a]["peak"][x]))
    return rows

if __name__=="__main__":
    study()
