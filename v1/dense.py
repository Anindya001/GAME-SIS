"""Direct dense verification of fresh coupled results at the nominal decision profiles."""
from pathlib import Path
from multiprocessing import Pool
import numpy as np,pandas as pd
import extend as x
from coupled import cycle_pfd
b=x.base
def dense(job):
    v,d,o=job
    a=x.A[x.names.index(v)]
    return [v,d,o,*[cycle_pfd(a,tuple(x.D[d]),tuple(x.O[o]),j,.99,.0001,st,True) for j in range(9) for st in (False,True)]]
if __name__=='__main__':
    r=pd.read_csv(b/'results/plans.csv')
    keys=set((row.vote,int(row.id.split('-')[1])//2*2,int(row.id.split('-')[2])) for row in r.itertuples())
    for t in pd.read_csv(b/'results/technology.csv').best.dropna():
        a,d,o,q=map(int,t.split('-'))
        keys.add((x.names[a],d//2*2,o))
    keys.update(("2oo3",d,o) for d,o in [(82,181),(86,181),(90,181),(94,181),(86,277),(86,261),(86,229),(90,277)])
    fresh=pd.read_csv(b/'inputs/scenarios.csv',float_precision='round_trip')
    cols=list(fresh)
    with Pool(4) as pool: df=pd.DataFrame(pool.map(dense,sorted(keys)),columns=cols)
    z=df.set_index(cols[:3])
    err=(z-fresh.set_index(cols[:3]).loc[z.index]).abs().max(axis=1)
    df['max_difference']=err.to_numpy()
    df.to_csv(b/'results/dense.csv',index=False)
    print(len(df)*18,err.max())
    assert err.max()<1.e-11
