"""Labelled channel CTMC between deterministic test events; exact matrix-exponential rewards."""
from itertools import combinations,product
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import expm
from model import SC, Y, params, MI, physics_group
E=Path(__file__).resolve().parents[1]/'evidence'

@lru_cache(None)
def states(n):
    return np.array(list(product(range(5),repeat=n)),dtype=int)

def chain(a,d,o,sc,structural,diverse_beta=False):
    k,n,b,v=a
    z=states(n); size=len(z); base=5**np.arange(n-1,-1,-1)
    Q=np.zeros((size,size))
    def add(dst,rate):
        Q[np.arange(size),dst@base]+=rate
    dd=np.tile(d,(n,1))
    if v and structural is True:
        dd[1::2,0]*=1.20
        dd[1::2,1]*=.90
    ld,ls,beta,dc_c,_,_,_,_,tau,qs,qp,alarm=params(dd,o,1,sc)
    # The minimum marginal rate funds common shocks; residual rates stay on each leg.
    beta0=beta[0]*(.005/.003 if diverse_beta and d[2] else 1.)
    sharedD=min(ld)*beta0; sharedS=.2*min(ls)*beta0
    systematic=.25 if structural else 0.
    hardware=(1-systematic)*(.2 if v else 1.)
    shared_scale=systematic+hardware
    dcommon=min(dc_c)
    qsC,qpC=.5*qs,.8*qp
    for j in range(n):
        safe=ls[j]-sharedS*shared_scale
        independent=ld[j]-sharedD*shared_scale
        rates=[safe+independent*dd[j,1]+alarm[j],independent*(1-dd[j,1])*qs,
               independent*(1-dd[j,1])*(qp-qs),independent*(1-dd[j,1])*(1-qp)]
        for mark,rate in enumerate(rates,1):
            dest=z.copy();dest[z[:,j]==0,j]=mark;add(dest,rate)
        dest=z.copy();dest[z[:,j]==1,j]=0;add(dest,1/tau)
    pairshare=.5 if structural is True else 0.
    shocks=[(list(range(n)),systematic+hardware*(1-pairshare))]
    shocks.extend((list(pair),hardware*pairshare/(n-1)) for pair in combinations(range(n),2))
    for legs,weight in shocks:
        if not weight:continue
        intensities=[sharedS+sharedD*dcommon,sharedD*(1-dcommon)*qsC,
                     sharedD*(1-dcommon)*(qpC-qsC),sharedD*(1-dcommon)*(1-qpC)]
        for mark,rate in enumerate(intensities,1):
            dest=z.copy();dest[:,legs]=np.where(z[:,legs]==0,mark,z[:,legs]);add(dest,rate*weight)
    Q[np.diag_indices(size)]-=Q.sum(axis=1)
    assert np.abs(Q.sum(axis=1)).max()<1e-12
    return Q

@lru_cache(None)
def risk_rewards(a,online):
    k,n,b,_=a;z=states(n)
    healthy=(z==0).sum(1); safe=(z==1).sum(1)
    rewards=[healthy+safe-b*(safe>0)<k]
    for j in range(n):
        rewards.append(((healthy+safe-(z[:,j]<2))<k) if online else np.zeros(len(z),bool))
    return np.column_stack(rewards)

def restore(p,n,j,kind,qfull,he):
    # Persistent independent marks S/P/F are eligible at successively stronger tests.
    # A full test gives every latent mode an independent detection chance qfull.
    a=p.reshape((5,)*n); a=np.moveaxis(a,j,0).copy()
    for mark in ([1,2,3,4] if kind==2 else [2,3] if kind==1 else [2]):
        recovered=a[mark]*(qfull if kind==2 and mark!=1 else 1.)
        a[mark]-=recovered;a[0]+=recovered
    induced=a[0]*he;a[0]-=induced;a[4]+=induced
    return np.moveaxis(a,0,j).reshape(-1)

@lru_cache(maxsize=1024)
def cycle_pfd(a,d,o,sc_id,qfull,he,structural,diverse_beta=False):
    sc=SC[sc_id];Q=chain(a,np.array(d),o,sc,structural,diverse_beta);n=a[1];size=len(Q)
    L,ts,tp,enh,fast,stock,on=o
    rewards=risk_rewards(a,on);nr=rewards.shape[1]
    aug=np.zeros((size+nr,size+nr));aug[:size,:size]=Q;aug[:size,size:]=rewards
    stepcache={}
    def op(t):
        if t not in stepcache:
            mat=expm(aug*t);stepcache[t]=(mat[:size,:size],mat[:size,size:])
        return stepcache[t]
    periods=round(12*L/ts); cycle_hours=L*Y
    p=np.zeros(size);p[0]=1.
    for iteration in range(100):
        old=p.copy();loss=0.
        for i in range(1,periods+1):
            kind=2 if i==periods else 1 if i%round(tp/ts)==0 else 0
            dt=(.25+.15*enh,1+.5*enh,2+enh)[kind]
            T,H=op(ts*Y/12-n*dt);loss+=p@H[:,0];p=p@T
            T,H=op(dt)
            for j in range(n):
                loss+=p@H[:,1+j];p=restore(p@T,n,j,kind,qfull,he)
        mass=p.sum()
        assert abs(mass-1)<5e-10 and p.min()>-1e-12
        p/=mass
        if np.abs(p-old).sum()<2e-12:break
    else:raise RuntimeError('periodic regime failed to converge')
    logic=5e-8 if sc_id==0 else 1e-7
    return float(logic+(1-logic)*loss/cycle_hours)

def run():
    df=pd.read_csv(E/'bounded_pareto.csv').head(20)
    out=[]
    for row in df.itertuples():
        a=(row.k,row.N,row.modified,row.diverse)
        d=(row.lambda_class,row.DC,row.CCF_control,0)
        o=(row.full_PTI_years,row.surveillance_months,row.partial_PTI_months,row.enhanced_test,row.fast_repair,row.stock,row.online_test)
        array_d=np.array([d]);array_o=np.array([o])
        screen=np.array([physics_group(array_d,array_o,[a],sc)[a][0,0,MI['pfd']] for sc in SC])
        for scid in range(len(SC)):
            for label,q,h,struct in [('matched',1.,0.,False),('imperfect_low',.995,1e-5,True),('imperfect_mid',.99,1e-4,True),('imperfect_high',.98,1e-3,True)]:
                exact=cycle_pfd(a,d,o,scid,q,h,struct)
                out.append((row.rank,row.architecture,scid,SC[scid][0],label,q,h,screen[scid],exact,screen[scid]-exact,exact<=9e-6))
        pd.DataFrame(out,columns='rank architecture scenario_id scenario variant q_full p_HE additive coupled additive_minus_coupled pass_pfd'.split()).to_csv(E/'coupled.csv',index=False)
        print(row.rank,flush=True)
if __name__=='__main__':run()
