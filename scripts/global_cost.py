"""Joint economic sensitivity for the worked PFD target."""
import inspect
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import qmc
from compute_physics import SM
from governance import sequential
from threshold import build_menu
import physical_model as physical
import solve

ROOT = Path(__file__).resolve().parents[1]
FACTORS = ("test_price","qualification_price","design_capacity","operations_capacity",
           "qualification_capacity","reliability_curvature")
LOWER = [.5,.5,.75,.75,.75,.5]
UPPER = [2.,2.,1.25,1.25,1.25,1.5]


def main():
    d,o,architectures,nominal,worst,_,_,lco=build_menu(return_lco=True)
    # Vary the quadratic engineering-hours coefficient only. Keep the
    # original cost function and recompute its associated hours gate.
    source=inspect.getsource(solve.costs)
    assert source.count("170*r*r")==1
    namespace=dict(vars(solve))
    exec(source.replace("relcost=1,","relcost=1,curvature=1,").replace(
        "170*r*r","170*curvature*r*r"),namespace)
    cost_model=namespace["costs"]
    samples=qmc.scale(qmc.Sobol(len(FACTORS),scramble=True,seed=44).random_base2(7),LOWER,UPPER)
    rows=[]
    for sample in samples:
        test,audit,*tail=sample
        scaling=np.array(tail[:3])
        capacities=physical.CAP*scaling
        hours=physical.HOURS*scaling
        masks, costs = {}, {}
        for a in architectures:
            c=cost_model(a,d,o,nominal[a],cap=capacities,hcap=hours,test=test,
                         audit=audit,curvature=tail[-1])
            c["vals"][...,1]+=250000*nominal[a][:,:,physical.MI["lco_entries"],None]
            c["W"]=c["vals"].sum(-1)
            c["B"][...,1]=np.maximum(c["vals"][...,1]/capacities[1],c["hrs"][...,1]/hours[1])
            c["B"][...,2]=np.maximum.reduce([c["vals"][...,2]/capacities[2],c["hrs"][...,2]/hours[2],
                                           c["review"]/(600*scaling[2])])
            c["peak"]=c["B"].max(axis=-1)
            c["bsum"]=c["B"].sum(axis=-1)
            c["adm"]=(c["peak"]<=1+1e-12)&((o[None,:,6,None]==0)|(a[1]>a[0]))
            f=solve.base_gate(a,worst[a],c,o,solve.REF)&(lco[a][:,:,None]<=.001)&(
                worst[a][:,:,SM["pfd"],None]<=.0009)
            if f.any():
                masks[a]=f
                costs[a]=c
        least=solve.global_pick(masks,costs)
        row=dict(zip(FACTORS,sample))
        if least is None:
            row.update(W0=np.nan,issued_cost=np.nan,premium_pct=np.nan,design="none")
        else:
            W0=costs[least[0]]["W"][least[1]]
            cost,a=min((costs[a]["W"][sequential(f,costs[a])],a) for a,f in masks.items())
            row.update(W0=W0,issued_cost=cost,premium_pct=100*(cost/W0-1),design=physical.name(a))
        rows.append(row)
    pd.DataFrame(rows).to_csv(ROOT/"data"/"joint_cost.csv",index=False)

if __name__=="__main__":
    main()
