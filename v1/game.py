"""Finite three-party effort game, retaining R6 physical and monetary gates."""
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
BASE=Path(__file__).resolve().parent
OUT=BASE/'results'
OUT.mkdir(exist_ok=True)
F=BASE/'inputs'
M=dict(np.load(F/'engineering.npz',allow_pickle=False))
A,D,O,names=[M[x] for x in ('A','D','O','names')]
tol=1.e-12
money=np.array([35000,40000,30000])
ann=sum(1.04**(-t) for t in range(1,31))
laws=['quadratic','exponential']
labels='capacity_D capacity_O capacity_Q development_F test_labour evidence_J automation_credit'.split()
default=(1.,)*len(labels)
def readrisk():
    a=pd.read_csv(F/'scenarios.csv',float_precision='round_trip')
    assert a.shape==(30624,21) and not a.duplicated(['vote','D_even','O']).any()
    assert np.isfinite(a.iloc[:,3:]).all().all()
    a['maximum']=a.iloc[:,3:].max(axis=1)
    old=pd.read_csv(F/'physical.csv',float_precision='round_trip')
    merged=old.merge(a,on=['vote','D_even','O'],validate='many_to_one')
    assert len(merged)==61248
    good=merged.evaluations==18
    error=(merged.maximum_evaluated_PFD-merged.maximum).abs()[good].max()
    assert error<1e-11 and ((merged.maximum<=np.where(merged.SIL==3,9e-5,9e-6))==merged.passes).all()
    # Earlier rejected records used structural corner 8 and sometimes the other variant.
    for count,fields in [(1,['c8b']),(2,['c8a','c8b'])]:
        t=merged[merged.evaluations==count]
        if len(t):assert (t[fields].max(axis=1)-t.maximum_evaluated_PFD).abs().max()<1e-11
    p=np.full_like(M['lco'],np.nan)
    for odd in [0,1]:
        p[pd.Index(names).get_indexer(a.vote),a.D_even+odd,a.O]=a.maximum
    safe=((M['mission_lb']>=.99)&(M['availability']>=.999)&(M['str']<=.01)&
          (M['channel_R1y']>=.70)&(M['restoration24']>=.45)&(M['lco']<=.001))
    assert np.array_equal(safe,np.isfinite(p))
    print('RAMS pass keys',safe.sum()//2,'matched decisions',len(merged),'max difference for full records',error,flush=True)
    # Online test project rule. Every class has incomplete automatic diagnostics.
    # At least one scheduled online test before each full proof test.
    # This menu uses one test mode for the complete schedule.
    partial_online=(O[:,6]==1) & (O[:,1] < 12*O[:,0])
    assert partial_online.sum()==136
    p[:,:,~partial_online]=np.nan
    return p
def eligible(case):
    k,n,b,v=A.T
    dc=D[None,:,1]
    z=((dc-.3)/.69)**2
    sf=(1+.08*z+dc*(1+.1*z))/(2+.18*z)
    return sf>=np.where((n-k)[:,None]==1,.9 if case==3 else .99,.6 if case==3 else .9)
def code(row):return '-'.join(str(int(j)) for j in row)
def pick(idx,peak,total):
    if idx.size==0:return None
    sub=idx[peak[idx]==np.min(peak[idx])]
    return sub[total[sub].argmin()]
def first_min(ix,keys,values):
    # Input in ascending menu order, hence the earliest tied action wins.
    k=keys[ix]
    low=np.full(int(k.max())+1,np.inf)
    np.minimum.at(low,k,values[ix])
    same=ix[values[ix]==low[k]]
    kk=keys[same]
    ids=np.full(len(low),len(keys),int)
    np.minimum.at(ids,kk,same)
    return same[same==ids[kk]]
class Menu:
    def __init__(self,pfd,case,law,target):
        self.law=law
        self.case=case
        self.target=target
        ix=np.argwhere((pfd<=.9*target)&eligible(case)[:,:,None])
        self.X=np.column_stack([np.repeat(ix,2,axis=0),np.tile([0,1],len(ix))])
        a,d,o,q=self.X.T
        self.a=a
        self.id={code(row):i for i,row in enumerate(self.X)}
        self.pfd=pfd[a,d,o]
        self.base=M['hours_'+law][a,d,o,q]
        self.review=M['review_'+law][a,d,o,q]
        self.cash=M[law][a,d,o,q]
        k,n,b,v=A[a].T
        L,s,p,t,f,w,on=O[o].T
        self.F=self.base[:,0]-(420+120*n+20*n*(n-1)+200*D[d,2]+220*b+240*v+160*D[d,3]+q*(100+25*n))
        self.J=(self.base[:,2]-q*(300+35*n))/(1-.28*q)
        self.discount=.28*q
        self.lab=n*((12/s-12/p)*(1+.4*t)+(12/p-1/L)*(3+t)+(6+2*t)/L)
        self.groups=[(a*288+o)*2+q,(a*144+d)*2+q,(a*144+d)*288+o]
        self.parents=[a*144+d,a*288+o]
    def model(self,parameters=default):
        cd,co,cq,fd,fo,fq,fa=parameters
        hD,hO,hQ=self.base.T
        dd=(fd-1)*self.F
        dq=self.J*((fq-1)*(1-self.discount*fa)-self.discount*(fa-1))
        e=np.column_stack([(hD+dd)/(6000*cd),(hO+(fo-1)*self.lab)/(1200*co),
                            np.maximum((hQ+dq)/(4000*cq),self.review/(600*cq))])
        jd,jo,jq=self.cash.T
        ok=((e.max(axis=1)<=1+1e-10)&(jd+dd*80/ann<=35000*(1+1e-10))&
            (jo<=40000*(1+1e-10))&(jq+dq*100/ann<=30000*(1+1e-10)))
        return e,ok
    def solve(self,params=default,limit=None,details=False):
        e,ok=self.model(params)
        if limit is not None:ok &= self.pfd<=limit
        ix=np.flatnonzero(ok)
        result=dict(case=self.case,law=self.law,target=self.target if limit is None else limit/.9,
                    feasible=len(ix),n_eq=0,**dict(zip(labels,params)))
        if not len(ix):return result
        peak=e.max(1)
        total=e.sum(1)
        joint=pick(ix,peak,total)
        eq=ix.copy()
        for j in [2,0,1]:
            k=self.groups[j]
            low=np.full(int(k.max())+1,np.inf)
            np.minimum.at(low,k[ix],e[ix,j])
            eq=eq[e[eq,j]<=low[k[eq]]+tol]
        best=pick(eq,peak,total)
        result.update(n_eq=len(eq),joint=code(self.X[joint]),joint_peak=peak[joint])
        last=first_min(ix,self.groups[2],e[:,2])
        for j,order in enumerate(['DOQ','ODQ']):
            b=first_min(last,self.parents[j],e[:,1-j])
            b=first_min(b,self.a,e[:,j])
            ref=pick(b,peak,total)
            result[order]=code(self.X[ref])
            result[order+'_vote']=names[self.a[ref]]
            result[order+'_peak']=peak[ref]
            if not len(eq):continue
            diff=e[ref]-e[eq]
            sig=diff.min(1)
            weak=eq[sig>=-tol]
            strict=eq[sig>tol]
            result[order+'_sigma']=sig.max()
            result[order+'_ref_stable']=bool(ref in eq)
            summary=pick(strict,peak,total)
            if summary is not None:
                for k,player in enumerate('DOQ'):
                    result[order+'_gain_'+player]=e[ref,k]-e[summary,k]
                result[order+'_new_PFD']=self.pfd[summary]
                result[order+'_old_PFD']=self.pfd[ref]
            result[order+'_weak']=len(weak)
            result[order+'_strict']=len(strict)
            result[order+'_pareto']=np.count_nonzero((sig>=-tol)&(diff.max(1)>tol))
            for name,subset in [('accepted',weak),('improved',strict)]:
                c=pick(subset,peak,total)
                if c is not None:
                    result[order+'_'+name]=code(self.X[c])
                    result[order+'_'+name+'_vote']=names[self.a[c]]
                    result[order+'_'+name+'_peak']=peak[c]
        if best is None:return result
        result.update(best=code(self.X[best]),vote=names[self.a[best]],peak=peak[best],
                      eD=e[best,0],eO=e[best,1],eQ=e[best,2],PFD=self.pfd[best],
                      gap_pp=100*(peak[best]-peak[joint]),joint_stable=bool(joint in eq))
        gains=(e[eq,None,:]-e[None,eq,:]).min(axis=2)
        strict=gains>tol
        result.update(incumbents_strict=strict.any(1).sum(),
                      same_arch_strict=(strict&(self.a[eq,None]==self.a[None,eq])).any(1).sum())
        # Track the legacy incumbents if eligible under the interim test rule.
        for caseid,label in [('4-62-69-1','A'),('4-30-276-1','B')]:
            if caseid not in self.id:continue
            initial=self.id[caseid]
            result[label+'_feasible']=bool(ok[initial])
            result[label+'_stable']=bool(initial in eq)
            if not ok[initial]:continue
            margin=(e[initial]-e[eq]).min(1)
            result[label+'_sigma']=margin.max()
            s=pick(eq[margin>tol],peak,total)
            if s is not None:result[label+'_selection']=code(self.X[s])
            goal=self.id.get('2-62-37-1')
            if goal in eq:
                result[label+'_to_proposal']=min(e[initial]-e[goal])
        if details:return result,ix,eq,e
        return result

def study(pfd,case,law,extra=False):
    p=.001 if extra else (1e-4 if case==3 else 1e-5)
    g=Menu(pfd,case,law,p)
    grid=product(*([(0.75,1.,1.25)]*3+[(.8,1.,1.2)]*4))
    df=pd.DataFrame(g.solve(z) for z in grid)
    suffix='loose' if extra else str(case)
    df.to_csv(OUT/f'grid_{suffix}_{law}.csv',index=False)
    print(case,law,len(df),df.vote.value_counts(dropna=False).to_dict(),flush=True)
    if extra:return
    rows=[]
    for limit in [40,50,60,70,80,90,100,110,120,130,140,150,160,170,180,190,200,225,250,300,400,600,900,1200,1500]:
        rows.append(dict(annual_O_hours=limit,**g.solve((1,limit/1200,1,1,1,1,1))))
    pd.DataFrame(rows).to_csv(OUT/f'operations_{case}_{law}.csv',index=False)
if __name__=='__main__':
    import multiprocessing as mp
    pfd=readrisk()
    jobs=[(pfd,case,law,extra) for case,extra in [(3,True),(3,False),(4,False)] for law in laws]
    with mp.Pool(6) as pool:
        pool.starmap(study,jobs)
