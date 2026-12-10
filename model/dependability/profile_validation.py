import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parents[1] / _d) for _d in ("decision", "dependability")]  # run directly
from pathlib import Path
import numpy as np
import pandas as pd
from coupled import cycle_pfd
import physical_model as pm
from scipy.stats import qmc
from model import MI,SC
from solve import costs,REF
from compute_physics import SCREEN,SM,MIN
from assumption_stress import result
from copy import copy
import types
E=Path(__file__).resolve().parents[1]/'evidence'

def profile(r):
    a=(r.k,r.N,r.modified,r.diverse)
    d=(r.lambda_class,r.DC,r.CCF_control,r.modularity)
    o=(r.full_PTI_years,r.surveillance_months,r.partial_PTI_months,r.enhanced_test,r.fast_repair,r.stock,r.online_test)
    return a,d,o

def check_coupled():
    df=pd.read_csv(E/'screening_pareto.csv')
    target=df.target.min()
    # Fill from the next less stringent target only if there are fewer than 20
    # nondominated rows; retain the original target and rank in every record.
    df=df.sort_values(['target','rank']).head(20);out=[]
    for r in df.itertuples():
        a,d,o=profile(r);d=(d[0],d[1],d[2],0)
        for j,sc in enumerate(SC):
            base=pm.physics_group(np.array([d]),np.array([o]),[a],sc)[a][0,0,MI['pfd']]
            for variant,q,e,struct in [('homogeneous',.99,1e-4,'equal'),('pair_and_asymmetric',.99,1e-4,True),('low_residual',.995,1e-4,True),('high_residual',.98,1e-4,True)]:
                p=cycle_pfd(a,d,o,j,q,e,struct,True)
                out.append((r.target,r.rank,r.architecture,j,variant,base,p,base-p))
        pd.DataFrame(out,columns='target rank architecture scenario variant screen coupled difference'.split()).to_csv(E/'screening_coupled.csv',index=False)
        print(r.target,r.rank,flush=True)

def sobol():
    import inspect
    tab=pd.read_csv(E/'screening_competitors.csv')
    data=[];wins=[]
    for j,z in enumerate(qmc.Sobol(4,scramble=True,seed=631).random_base2(5)):
        ns=dict(vars(pm))
        src=inspect.getsource(pm.params).replace('dc_c=.5*dc',f'beta=np.minimum(.2,beta*{.8+.4*z[2]});dc_c=.5*dc').replace('tau=(4 if fast',f'tau={.8+.4*z[3]}*(4 if fast')
        exec(src,ns);f=types.FunctionType(pm.physics_group.__code__,ns,argdefs=pm.physics_group.__defaults__)
        for r in tab.itertuples():
            a,d,o=profile(r)
            low=max(1e-6,d[0]*.8);high=min(1e-4,d[0]*1.2)
            dc0=max(.30,d[1]*.8);dc1=min(.80,d[1]*1.2)
            D=np.array([[low+(high-low)*z[0],dc0+(dc1-dc0)*z[1],d[2],d[3]]]);O=np.array([o])
            v=np.stack([f(D,O,[a],sc)[a][0,0] for sc in SC]);nom=v[0][None,None,:]
            c=costs(a,D,O,nom);q=int(r.Q_id)
            charge=250000*v[0,pm.MI['lco_entries']]
            b=c['B'][0,0,q].copy();b[1]=max((c['vals'][0,0,q,1]+charge)/pm.CAP[1],c['hrs'][0,0,q,1]/pm.HOURS[1])
            phys=all([v[:,MI['pfd']].max()<=.9*r.target,v[:,MI['mission_lb']].min()>=REF['mission'],v[:,MI['availability']].min()>=REF['avail'],v[:,MI['str']].max()<=REF['strmax'],v[:,MI['channel_R1y']].min()>=REF['chR'],v[:,MI['restoration24']].min()>=REF['rest'],v[:,pm.MI['lco_entries']].max()<=.001,b.max()<=1])
            data.append((j,r.target,r.architecture,phys,b.max(),b.sum(),c['W'][0,0,q]+charge,D[0,0],D[0,1],.8+.4*z[2],.8+.4*z[3]))
    tab=pd.DataFrame(data,columns='draw target architecture admitted peak bsum cost rate dc beta_multiplier repair_multiplier'.split())
    for (j,p),g in tab.groupby(['draw','target']):
        f=g[g.admitted];f=f[f.cost<=f.cost.min()*1.10+1e-7]
        wins.append((j,p,f.sort_values(['peak','bsum','cost']).iloc[0].architecture if len(f) else 'none'))
    tab.to_csv(E/'screening_sobol_profiles.csv',index=False)
    pd.DataFrame(wins,columns=['draw','target','winner']).to_csv(E/'screening_sobol_winners.csv',index=False)
if __name__=='__main__':
    import sys
    if 'sobol' in sys.argv:sobol()
    else:check_coupled()
