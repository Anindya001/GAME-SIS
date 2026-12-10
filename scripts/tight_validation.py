"""Re-screen the tightest feasible PFD target in the ±20% boundary band."""
from pathlib import Path
import numpy as np
import pandas as pd
from compute_physics import SM
from coupled import cycle_pfd
from governance import sequential
import physical_model as physical
from threshold import build_menu
import solve

ROOT = Path(__file__).resolve().parents[1]


def main():
    d,o,arches,_,worst,costs,gates=build_menu()
    p=1e-5
    ceiling=.9*p
    rec=[]
    masks={}
    for a in arches:
        screen=worst[a][:,:,SM["pfd"]]
        coupled=screen.copy()
        band=gates[a].any(axis=-1)&(screen>=.8*ceiling)&(screen<=1.2*ceiling)
        for i,j in np.argwhere(band):
            design=(*d[i,:3],0.)
            operation=tuple(o[j])
            exact=max(cycle_pfd(a,design,operation,s,.99,1e-4,True,True)
                      for s in range(len(physical.SC)))
            coupled[i,j]=exact
            rec.append((physical.name(a),i,j,screen[i,j],exact,screen[i,j]<=ceiling,exact<=ceiling))
        masks[a]=gates[a]&(coupled[:,:,None]<=ceiling)
    a,x=solve.global_pick(masks,costs)
    least=costs[a]["W"][x]
    money,b,y=min((costs[b]["W"][seq],b,seq) for b,f in masks.items() if f.any()
                    for seq in [sequential(f,costs[b])])
    result=pd.DataFrame(rec,columns="architecture design_idx operation_idx screen coupled screen_pass coupled_pass".split())
    assert len(result)==112
    result.to_csv(ROOT/"data"/"tight_band_ctmc.csv",index=False)
    pd.DataFrame([dict(target=p,profiles=sum(int(f.sum()) for f in masks.values()),
                       least_cost=least,least_vote=physical.name(a),sequence_cost=money,
                       sequence_vote=physical.name(b),sequence_premium=100*(money/least-1))]).to_csv(
                         ROOT/"data"/"tight_band_outcomes.csv",index=False)

if __name__=="__main__":
    main()
