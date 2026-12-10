"""Coupled PFD boundary-band screening with shared interval exponentials."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import argparse

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, eye
from scipy.special import gammainc

from compute_physics import SM
from coupled import chain, cycle_pfd, restore, risk_rewards
from governance import sequential
import physical_model as pm
import solve
from threshold import build_menu

ROOT = Path(__file__).resolve().parents[1]
TARGETS = (1e-3, 1e-4, 1e-5)
COVERAGE = .99
ERROR = 1e-4

def exponential_pair(generator, reward, duration):
    """Uniformisation on a short interval, followed by sparse double steps."""
    rate=float(-generator.diagonal().min())
    scales=max(0,int(np.ceil(np.log2(rate*duration/.25))))
    dt=duration/(2**scales)
    alpha=rate*dt
    identity=eye(len(generator),format="csr")
    jump=csr_matrix(generator)/rate+identity
    power=identity
    weight=np.exp(-alpha)
    transition=weight*identity
    integrated=gammainc(1,alpha)/rate*reward
    for k in range(1,15):
        power=power@jump
        weight*=alpha/k
        transition=transition+weight*power
        integrated+=gammainc(k+1,alpha)/rate*(power@reward)
    def stochastic(matrix):
        return matrix.multiply(1/np.asarray(matrix.sum(axis=1))).tocsr()
    transition=stochastic(transition)
    for _ in range(scales):
        integrated+=transition@integrated
        transition=stochastic(transition@transition)
    return transition,integrated


def evaluate(task):
    key, profiles = task
    n, diversity, rate, coverage, mitigation, enhanced, fast, stock = key
    design = (rate, coverage, mitigation, 0.)
    choices = sorted({(a, bool(o[-1])) for a, o in profiles})
    reward = {}
    cursor = 0
    for a,on in choices:
        matrix = risk_rewards(a,on)
        for j in range(n+1):
            key_bytes = matrix[:,j].tobytes()
            if key_bytes not in reward:
                reward[key_bytes] = (cursor,matrix[:,j])
                cursor += 1
    indices = {choice: [reward[risk_rewards(*choice)[:,j].tobytes()][0] for j in range(n+1)] for choice in choices}
    columns = np.column_stack([v[1] for v in reward.values()])
    size = len(columns)
    maximum = {profile:0. for profile in profiles}
    for scenario, sc in enumerate(pm.SC):
        a,o = profiles[0]
        Q = chain(a,np.asarray(design),o,sc,True,True)
        spans = {}
        for a,o in profiles:
            L,ts,tp,_,_,_,on=o
            k_periods=round(12*L/ts)
            J = indices[a,bool(on)]
            steps=[]
            for i in range(1,k_periods+1):
                kind=2 if i==k_periods else 1 if i%round(tp/ts)==0 else 0
                duration=(.25+.15*enhanced,1+.5*enhanced,2+enhanced)[kind]
                dt=ts*pm.Y/12-n*duration
                for t in (dt,duration):
                    if t not in spans:
                        spans[t]=exponential_pair(Q,columns,t)
                T,H=spans[dt]
                S,R=spans[duration]
                steps.append((T,H[:,J[0]],S,R[:,J[1:]],kind))
            p=np.zeros(size)
            p[0]=1.
            for iteration in range(100):
                old=p.copy()
                loss=0.
                for T,H,S,R,kind in steps:
                    loss+=p@H
                    p=p@T
                    for j in range(n):
                        loss+=p@R[:,j]
                        p=restore(p@S,n,j,kind,COVERAGE,ERROR)
                mass=p.sum()
                assert abs(mass-1)<5e-10 and p.min()>-1e-12
                p/=mass
                if abs(p-old).sum()<2e-12:
                    break
            else:
                raise RuntimeError(f"Periodic iteration did not converge: {design}, {a}, {o}")
            logic=5e-8 if scenario==0 else 1e-7
            value=float(logic+(1-logic)*loss/(L*pm.Y))
            maximum[a,o]=max(value,maximum[a,o])
            # Independently check the first case of each memory group against the original routine.
            if scenario in (0,8) and (a,o)==profiles[0] and len(profiles)>=14:
                expected=cycle_pfd(a,design,o,scenario,COVERAGE,ERROR,True,True)
                assert np.isclose(value,expected,rtol=0,atol=1e-12),(value,expected)
    return maximum


def main(workers):
    d,o,arches,_,worst,costs,gates=build_menu()
    selected = {p:{} for p in TARGETS}
    group = defaultdict(set)
    for p in TARGETS:
        for a in arches:
            screen=worst[a][:,:,SM["pfd"]]
            ceiling=.9*p
            band=gates[a].any(axis=-1)&(screen>=.8*ceiling)&(screen<=1.2*ceiling)
            points = np.argwhere(band)
            selected[p][a]=points
            for i,j in points:
                option=tuple(o[j])
                key=(a[1],a[3],*d[i,:3],*option[3:6])
                group[key].add((a,option))
    tasks=[(key,sorted(profiles)) for key,profiles in group.items()]
    tasks.sort(key=lambda task:(task[0][0],len(task[1])),reverse=True)
    print(f"{len(tasks)} generator groups, {sum(len(rows) for _,rows in tasks)} unique vote/schedule options",flush=True)
    evidence={}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i,(task,result) in enumerate(zip(tasks,pool.map(evaluate,tasks)),start=1):
            designs=task[0][2:5]
            evidence.update({(a,designs,schedule):v for (a,schedule),v in result.items()})
            if i%10==0 or i==len(tasks):
                print(f"Validated {i}/{len(tasks)} generator groups",flush=True)

    records=[]
    summaries=[]
    for p in TARGETS:
        limit=.9*p
        masks={}
        for a in arches:
            screen=worst[a][:,:,SM["pfd"]]
            coupled=screen.copy()
            for i,j in selected[p][a]:
                value=evidence[a,tuple(d[i,:3]),tuple(o[j])]
                coupled[i,j]=value
                records.append((p,pm.name(a),i,j,screen[i,j],value,screen[i,j]<=limit,value<=limit))
            masks[a]=gates[a]&(coupled[:,:,None]<=limit)
        a0,x0=solve.global_pick(masks,costs)
        W0=costs[a0]["W"][x0]
        replies=[(a,sequential(f,costs[a])) for a,f in masks.items() if f.any()]
        a,s=min(replies,key=lambda item:costs[item[0]]["W"][item[1]])
        ws=costs[a]["W"][s]
        fc={a:f&(costs[a]["W"]<=1.1*W0+1e-7) for a,f in masks.items()}
        candidates=[(a,sequential(f,costs[a])) for a,f in fc.items() if f.any()]
        b,y=min(candidates,key=lambda item: tuple(costs[item[0]][k][item[1]] for k in ("peak","bsum","W")))
        bc=costs[b]["W"][y]
        summaries.append((p,sum(int(f.sum()) for f in masks.values()),W0,pm.name(a0),ws,pm.name(a),
                          100*(ws/W0-1),bc,pm.name(b),100*(bc/W0-1)))
    data=pd.DataFrame(records,columns="target architecture design_idx operation_idx screen coupled screen_pass coupled_pass".split())
    assert data.groupby("target").size().to_dict()=={1e-5:112,1e-4:2080,1e-3:1832}
    prior=pd.read_csv(ROOT/"data"/"tight_band_ctmc.csv")
    assert np.allclose(prior.coupled,data[data.target.eq(1e-5)].coupled,rtol=0,atol=1e-12)
    data.to_csv(ROOT/"data"/"coupled_bands.csv",index=False)
    table=pd.DataFrame(summaries,columns="target profiles W0 least_vote final_cost final_vote final_pct binding_cost binding_vote binding_pct".split())
    table.to_csv(ROOT/"data"/"coupled_outcomes.csv",index=False)
    print(table.to_string(index=False))

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=1)
    main(parser.parse_args().workers)
