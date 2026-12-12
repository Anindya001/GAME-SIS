"""Cross-check the switch enumeration and record testable departures at reference allocations."""
from game import *
from itertools import combinations
r=readrisk()
records=[];counts=[];blocking=[];gainrows=[];bound=[]
for case,p in [(3,.001),(3,.0001),(4,.00001)]:
 for law in laws:
    h=Menu(r,case,law,p)
    b,ix,eq,e=h.solve(details=True)
    g=pd.read_csv(OUT/'incumbents.csv')
    g=g[(g.law==law)&(g.p==p)]
    assert set(g.incumbent)=={code(h.X[i]) for i in eq}
    X=h.X
    fb=h.id[b['ODQ']]
    filters=dict(p=p,law=law)
    for i in eq:
        x=X[i];z=g[g.incumbent==code(x)].iloc[0]
        # Different calculation: enumerate ordered pairs, count both notions of improvement.
        lowers=[];weak=[]
        for j in eq:
            if all(e[j,k]+tol<e[i,k] for k in range(3)): lowers.append(j)
            if all(e[j,k]<=e[i,k]+tol for k in range(3)) and any(e[j,k]+tol<e[i,k] for k in range(3)):weak.append(j)
        assert len(lowers)==z.n_strict and len(weak)==z.n_pareto
        assert len([j for j in lowers if X[j,0]==x[0]])==z.within
        if lowers:
            j=min(lowers,key=lambda j:(max(e[j]),sum(e[j]),tuple(X[j])))
            assert code(X[j])==z.choice
        for size in [1,2,3]:
            for group in combinations(range(3),size):
                if size==3: J=ix
                else:
                    fixed=[0]+[1+t for t in range(3) if t not in group]
                    J=ix[np.all(X[ix][:,fixed]==x[fixed],axis=1)]
                J=J[J!=i]
                if len(J):
                    diff=(e[i]-e[J])[:,list(group)]
                    d=diff.min(1)
                    best=J[d.argmax()]
                    strict=(d>tol).sum()
                    weak=((d>=-tol)&(diff.max(1)>tol)).sum()
                else: strict=weak=0
                if size==1:assert strict==0
                who=''.join('DOQ'[t] for t in group)
                records.append(dict(**filters,plan=z.incumbent,vote=z.vote,ODQ=i==fb,group=who,size=size,tested=len(J),strict=strict,pareto=weak,best_if_profitable=code(X[best]) if strict else '',largest_min_gain=d.max() if len(J) else np.nan))
                if size==2 and strict:
                    blocking.append(dict(**filters,plan=z.incumbent,change=code(X[best]),group=who,**dict(zip(['gain_D','gain_O','gain_Q'],e[i]-e[best]))))
        if p==.001 and x[0]==2:
          gainrows.append(dict(**filters,plan=z.incumbent,**dict(zip(['gain_D','gain_O','gain_Q'],e[fb]-e[i])),peak=max(e[i]),PFD=h.pfd[i]))
    # Intersections of consent, fixed-architecture equilibrium and the architecture change.
    Fimprove=(e[ix]<e[fb]-tol).all(1)
    counts.append(dict(**filters,feasible=len(ix),strict_before=Fimprove.sum(),stable=len(eq),strict_stable=b['ODQ_strict'],same_vote_before=sum(h.a[ix[Fimprove]]==h.a[fb]),best_before=code(X[pick(ix[Fimprove],e.max(1),e.sum(1))]) if Fimprove.any() else ''))
for k,v in [('group_checks',records),('blocking',blocking),('gainrows',gainrows),('consent',counts)]:
 pd.DataFrame(v).to_csv(OUT/(k+'.csv'),index=False)
a=pd.read_csv(OUT/'group_checks.csv')
c=pd.read_csv(OUT/'coalitions.csv')
two=a[a['size']==2].merge(c,left_on=['p','law','plan','group'],right_on=['p','law','plan','coalition'],validate='one_to_one')
assert (two.strict_x==two.strict_y).all() and (two.tested_x==two.tested_y).all() and len(two)==len(c)
print('Checks matched,',len(c)//3,'equilibrium instances,',len(a),'group comparisons')
