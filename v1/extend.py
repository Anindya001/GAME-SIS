"""Complete every missing corner of the R6 classified physical domain."""
from pathlib import Path
import sys,os,time,ctypes as ct, csv
from collections import defaultdict
from multiprocessing import Pool
import numpy as np
import pandas as pd
base=Path(__file__).resolve().parent
sys.path.insert(0,str(Path(os.environ.get('GAME_SIS_ROOT',base.parent/'repo')).resolve()/'scripts/r5'))
import engine
from coupled import chain,risk_rewards,SC
z=np.load(base/'inputs/engineering.npz')
A=[tuple(map(int,a)) for a in z['A']]
D,O,names=z['D'],z['O'],z['names'].tolist()
lib=ct.CDLL(str(base/'propagate.so'))
f=lib.evaluate
f.argtypes=[ct.c_int]*3+[ct.c_void_p]*4
f.restype=None
def run(task):
    group,items=task
    n,v,d,eh,fast,stock=group
    choices=sorted({(a,int(O[o,-1])) for a,o in items})
    schedules=sorted({tuple(O[o,:4]) for a,o in items})
    rr=np.ascontiguousarray(np.hstack([risk_rewards(A[a],on) for a,on in choices]),dtype=float)
    pp=np.ascontiguousarray(schedules,dtype=np.int32)
    out=np.empty((len(schedules),len(choices)))
    vals=[]
    a0,o0=items[0]
    for j in range(9):
        for st in [False,True]:
            q=np.ascontiguousarray(chain(A[a0],D[d],tuple(O[o0]),SC[j],st,True))
            f(n,rr.shape[1],len(pp),q.ctypes.data,rr.ctypes.data,pp.ctypes.data,out.ctypes.data)
            logic=5e-8 if not j else 1e-7
            vals.append(logic+(1-logic)*out)
    vv=np.stack(vals,axis=-1)
    return [[names[a],d,o,*vv[schedules.index(tuple(O[o,:4])),choices.index((a,int(O[o,-1])))]] for a,o in items]
if __name__=='__main__':
    start=time.monotonic()
    raw=pd.read_csv(base/'inputs/physical.csv',float_precision='round_trip').query('SIL==3')
    groups=defaultdict(list)
    for t in raw.itertuples():
        a=names.index(t.vote)
        groups[(A[a][1],A[a][3],t.D_even,*O[t.O,3:6])].append((a,t.O))
    tasks=list(groups.items())
    np.random.default_rng(47).shuffle(tasks)
    path=base/'inputs/scenarios.csv'
    fields=['vote','D_even','O']+['c'+str(j)+st for j in range(9) for st in ['a','b']]
    with path.open('w',newline='') as h,Pool(int(os.getenv('WORKERS','8'))) as pool:
        w=csv.writer(h);w.writerow(fields)
        for i,rows in enumerate(pool.imap(run,tasks),1):
            w.writerows(rows)
            if i%16==0 or i==1:
                h.flush();print(i,len(tasks),round(time.monotonic()-start,1),flush=True)
    x=pd.read_csv(path,float_precision='round_trip')
    y=raw.merge(x,on=fields[:3],validate='1:1')
    mx=y[fields[3:]].max(axis=1)
    check=y.evaluations==18
    print('max diff',abs(mx[check]-y.maximum_evaluated_PFD[check]).max())
    assert len(y)==30624 and abs(mx[check]-y.maximum_evaluated_PFD[check]).max()<1e-11
    assert ((mx<=9e-5)==y.passes).all()
    print('finished',flush=True)
