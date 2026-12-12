"""Recheck the review comparisons from full feasible sets and independently sorted decision trees."""
from game import *
from study10 import load
def inspect(g,ix,w,ref,result):
    candidates=ix[np.all(w[ref]-w[ix]>tol,axis=1)]
    assert result.before==len(candidates)
    if not len(candidates):
        assert pd.isna(result.raw) and not result.unstable
        return
    values=w[candidates]
    top=candidates[np.lexsort((candidates,values.sum(1),values.max(1)))[0]]
    assert code(g.X[top])==result.raw
    savings=[]
    for j in range(3):
        z=ix
        for k in [0,1,2,3]:
            if k!=j+1:z=z[g.X[z,k]==g.X[top,k]]
        savings.append(w[top,j]-min(w[z,j]))
    assert abs(max(savings)-result.raw_regret)<1e-12 and (max(savings)>tol)==result.unstable
def tree(g,ix,w,order,truth,record):
    rem=ix
    for j in order[::-1]+'A':
        mover='DOQ'.find(j)
        if j=='Q':key=g.X[rem,0]*1000000+g.X[rem,1]*1000+g.X[rem,2]
        elif j==order[1]:key=g.a[rem]*1000+g.X[rem,1+'DOQ'.index(order[0])]
        elif j=='A':key=np.zeros(len(rem),int)
        else:key=g.a[rem]
        val=w[rem,mover] if j!='A' else w[rem].max(1)
        rank=np.lexsort((rem,w[rem].sum(1) if j=='A' else rem,val,key))
        start=np.r_[0,np.flatnonzero(np.diff(key[rank]))+1]
        count=np.diff(np.r_[start,len(rank)])
        test=start[count>=2]
        gap=min(val[rank[test+1]]-val[rank[test]],default=np.inf)
        row=truth[truth.stage==j].iloc[0]
        assert abs(row.gap-gap)<1e-14 and row.nodes==len(start)
        rem=rem[rank[start]]
    assert code(g.X[rem[0]])==record.source
def run(job):
    pfd,s,p,l,tag=job
    g=Menu(pfd,s,l,p)
    rows=load('review_grid')
    df=load('grid_'+tag+'_'+l)
    for t in rows[(rows.p==p)&(rows.law==l)].itertuples():
        k=df.iloc[t.setting];w,ok=g.model(tuple(k[v] for v in labels))
        assert t.source==k[t.order]
        inspect(g,np.flatnonzero(ok),w,g.id[t.source],t)
        assert t.after==k[t.order+'_strict']
        if t.after:assert t.stable==k[t.order+'_improved']
    def sel(file):
        a=load(file);return a[(a.p==p)&(a.law==l)]
    b,ix,eq,w=g.solve(details=True)
    if p==.001 and l=='quadratic':
        a=g.id['5-86-181-0']; x=g.id['4-48-181-0']; z=g.id['2-86-181-0']
        y=g.id['4-78-181-0']
        src=sel('review_starts')
        row=src[src.source=='5-86-181-0'].iloc[0]
        assert row.raw=='4-48-181-0' and row.stable=='2-86-181-0'
        assert g.groups[0][x]==g.groups[0][y] and w[x,0]-w[y,0]>0
        assert np.all(w[y,1:]>w[x,1:])
        evidence=[]
        for h in [a,x,y,z]:
            delta=w[h]-w[ix]
            count=int(((delta.min(1)>=-tol)&(delta.max(1)>tol)).sum())
            if h in [x,z]: assert count==0
            evidence.append(dict(plan=code(g.X[h]),vote=names[g.a[h]],development=w[h,0],operations=w[h,1],qualification=w[h,2],peak=w[h].max(),pfd=g.pfd[h],dominators=count,equilibrium=h in eq))
        pd.DataFrame(evidence).to_csv(OUT/'worked_switch.csv',index=False)
    for t in sel('review_starts').itertuples():
        inspect(g,ix,w,g.id[t.source],t)
        y=eq[np.all(w[g.id[t.source]]-w[eq]>tol,axis=1)]
        if len(y):
            choice=min(y,key=lambda j:(g.cash[j].sum(),max(w[j]),sum(w[j]),j))
            assert t.cost==code(g.X[choice])
    for t in sel('review_reference').itertuples():
        a=sel('review_gaps');tree(g,ix,w,t.order,a[a.order==t.order],t)
        if t.friction:
            z=ix[np.all(w[g.id[t.source]]-w[ix]>tol,axis=1)]
            assert t.friction==4 and t.stable==t.relaxed
            assert sum(all((w[n,j]-w[ix[g.groups[j][ix]==g.groups[j][n]],j].min())<=.005+tol for j in range(3)) for n in z)==4
    print('Passed',s,p,l,flush=True)
if __name__=='__main__':
    import multiprocessing as mp
    b=load('review_grid');starts=load('review_starts');edges=load('review_edges')
    def check(d,nums):
        assert [len(d),int((d.before>0).sum()),int((d.after>0).sum())]+[int(d[k].sum()) for k in ['unstable','lost','changed','arch','vote','cost_change','cost_arch','tie_change']]==nums
    check(b[b.order=='ODQ'],[13122,3774,3258,654,516,138,30,30,0,0,0])
    check(b[b.order=='DOQ'],[13122]+[0]*10)
    check(starts,[119,92,89,15,3,12,10,10,27,6,0])
    assert [len(edges),edges.unstable.sum(),edges.vote.sum()]==[387,54,50]
    P=readrisk()
    with mp.Pool(6) as pool:
        pool.map(run,[(P,s,p,l,t) for s,p,t in [(3,.001,'loose'),(3,.0001,'3'),(4,.00001,'4')] for l in laws])
    print('R12 audit passed.')
