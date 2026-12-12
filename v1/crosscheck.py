"""Check large differences with extended precision and further subdivision."""
import numpy as np, pandas as pd,ctypes as ct
from pathlib import Path
import tempfile, subprocess
import extend as model
b=model.base
data=pd.read_csv(b/'inputs/scenarios.csv',float_precision='round_trip')
old=pd.read_csv(b/'inputs/physical.csv',float_precision='round_trip')
cols=list(data)[3:]
z=old.merge(data,on=['vote','D_even','O'])
z['new']=np.select([z.evaluations==1,z.evaluations==2],[z.c8b,z[['c8a','c8b']].max(1)],z[cols].max(1))
z['diff']=abs(z.new-z.maximum_evaluated_PFD)
assert (z.evaluations.isin([1,2,18])).all()
out=[]
src=(b/'propagate.cpp').read_text().replace('double','long double').replace('nu*t>.14','nu*t>.037').replace('w.end(),0.','w.end(),0.L').replace(',0.)',',0.L)').replace('l<=14','l<=17').replace('l<14','l<17')
# Keep the Python interface in binary64, convert the full calculation to long double.
src=src.replace('void evaluate(','void high(')
src+="""
extern "C" void evaluate(int N,int m,int nr,double*q,double*r,int*plans,double*out){
 int n=N==3?125:625;
 V qq(q,q+n*n),rr(r,r+n*m),y(nr*m/(N+1));
 high(N,m,nr,qq.data(),rr.data(),plans,y.data());
 copy(y.begin(),y.end(),out);
}
"""
with tempfile.TemporaryDirectory() as tmp:
    inp=Path(tmp)/'higher.cpp'
    inp.write_text(src)
    so=Path(tmp)/'higher.so'
    subprocess.run(['g++','-std=c++17','-O3','-shared','-fPIC',str(inp),'-o',str(so)],check=True)
    lib=ct.CDLL(str(so))
    lib.evaluate.argtypes=model.f.argtypes
    lib.evaluate.restype=None
    model.f=lib.evaluate
    checks=z[z['diff']>1.e-12].drop_duplicates(['vote','D_even','O'])
    for t in checks.itertuples():
        a=model.names.index(t.vote)
        _,n,_,v=model.A[a]
        values=model.run(((n,v,t.D_even,*model.O[t.O,3:6]),[(a,t.O)]))[0][3:]
        diff=max(abs(np.array(values)-np.array([getattr(t,k) for k in cols])))
        out.append([t.vote,t.D_even,t.O,t.diff,diff])
p=pd.DataFrame(out,columns='vote D_even O old_difference extended_difference'.split())
print(p.shape,p.max(),flush=True)
p.to_csv(b/'results/precision.csv',index=False)
assert p.extended_difference.max()<1e-12
