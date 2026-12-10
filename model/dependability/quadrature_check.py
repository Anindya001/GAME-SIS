"""Independent exact normal-operation reward with simultaneous imperfect test resets."""
import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parents[1] / _d) for _d in ("decision", "dependability")]  # run directly
from pathlib import Path
from functools import lru_cache
import numpy as np
import pandas as pd
from scipy.linalg import expm
import physical_model as pm
from coupled import states,restore,risk_rewards
from profile_validation import profile
E=Path(__file__).resolve().parents[1]/'evidence'

@lru_cache(None)
def exact(a,d,o,j):
    D=np.array([d]);sc=pm.SC[j];_,_,_,_,r,u,_,_,tau,qs,qp,_=pm.params(D,o,2 if a[3] else 1,sc)
    n=a[1];z=states(n);N=len(z);base=5**np.arange(n-1,-1,-1);Q=np.zeros((N+1,N+1))
    for leg in range(n):
        for old,new,rate in [(0,1,r[0]),(0,2,u[0]*qs),(0,3,u[0]*(qp-qs)),(0,4,u[0]*(1-qp)),(1,0,1/tau)]:
            ix=np.where(z[:,leg]==old)[0]
            Q[ix,ix+(new-old)*base[leg]]+=rate
            Q[ix,ix]-=rate
    Q[:N,N]=risk_rewards(a,1)[:,0]
    L,ts,tp=o[:3];m=round(12*L/ts);mp=round(tp/ts)
    mat=expm(Q*(ts*pm.Y/12));T=mat[:N,:N];H=mat[:N,N];p=np.zeros(N);p[0]=1
    for _ in range(100):
        old=p.copy();integral=0.
        for i in range(1,m+1):
            integral+=p@H;p=p@T
            kind=2 if i==m else 1 if i%mp==0 else 0
            for leg in range(n):p=restore(p,n,leg,kind,.99,1e-4)
        assert abs(p.sum()-1)<2e-10
        p/=p.sum()
        if np.abs(p-old).sum()<2e-13:return integral/(L*pm.Y)
    raise ValueError('Periodic state did not converge')

def run():
    df=pd.read_csv(E/'screening_pareto.csv').sort_values(['target','rank']).head(20);rows=[]
    for row in df.itertuples():
        a,d,o=profile(row);d=(d[0],d[1],d[2],0)
        for j in (0,8):
            e=exact(a,d,o,j)
            for m in (10,20,40):
                z=pm.physics_group(np.array([d]),np.array([o]),[a],pm.SC[j],order=m)[a][0,0,pm.MI['pfd_ind']]
                rows.append((row.rank,j,m,e,z,z-e))
    pd.DataFrame(rows,columns='rank scenario order exact quadrature difference'.split()).to_csv(E/'screening_quadrature.csv',index=False)
if __name__=='__main__':run()
