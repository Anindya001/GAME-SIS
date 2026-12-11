"""Numerical cross-check of the stable transition/reward operator."""
from pathlib import Path
import sys
import numpy as np
from scipy.linalg import expm
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"r5"))
import engine as E
from coupled import chain,risk_rewards
from model import SC
nchecks=0
for a in [(2,3,0,0),(2,4,0,0),(2,4,1,1)]:
    for d in [(3e-7,.9,1.,0.),(1e-5,.6,0.,0.)]:
        for j in [0,8]:
            for st in [False,True]:
                o=(1.,6.,12.,1.,1.,0.,1.)
                Q=chain(a,np.array(d),o,SC[j],st,True)
                R=risk_rewards(a,o[-1]).astype(float)
                n,m=R.shape
                aug=np.zeros((n+m,n+m));aug[:n,:n]=Q;aug[:n,n:]=R
                for t in [0.4,2190.,4380.]:
                    P,H=E.stable_reward_expm(Q,R,t)
                    M=expm(aug*t)
                    assert np.max(abs(P.sum(1)-1))<1e-13
                    assert P.min()>=0 and H.min()>=0
                    assert np.max(abs(P-M[:n,:n]))<2e-8
                    assert np.max(abs(H-M[:n,n:]))<2e-8*max(1.,t)
                    nchecks+=1
print(f"{nchecks} independent dense-operator comparisons passed")
