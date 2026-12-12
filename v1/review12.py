"""Controlled comparisons. Each default order is evaluated on the same grid.
The unit for incumbent comparisons is a starting plan, not an ordered move."""
from game import *
from study10 import regrets, load
def backward(g,ix,e,first):
    history=[]; a=ix
    for k,j in [(g.groups[2],2),(g.parents[first],1-first),(g.a,first),(np.zeros(len(e),int),-1)]:
        v=e[:,j] if j>=0 else e.max(1)
        winners=first_min(a,k,v) if j>=0 else np.array([pick(a,v,e.sum(1))])
        w=np.full(k[a].max()+1,np.inf)
        w[k[winners]]=v[winners]
        alt=a[~np.isin(a,winners)]
        gaps=v[alt]-w[k[alt]]
        assert (gaps>=0).all()
        history.append((len(winners),sum(gaps==0),np.min(gaps,initial=np.inf),np.min(gaps[gaps>0],initial=np.inf)))
        a=winners
    return history,a[0]
def costs(g,p):
    _,_,_,fd,_,fq,fa=p
    return g.cash.sum(1)+(80*(fd-1)*g.F+100*g.J*((fq-1)*(1-g.discount*fa)-g.discount*(fa-1)))/ann
def contrast(g,x,ix,r,w,peak,total,cash):
    valid=ix[(w[x,0]-w[ix,0]>tol)&(w[x,1]-w[ix,1]>tol)&(w[x,2]-w[ix,2]>tol)]
    eq=valid[r[valid]<=tol]
    fr=valid[r[valid]<=.005+tol]
    z=pick(valid,peak,total);y=pick(eq,peak,total);t=pick(fr,peak,total)
    def best(vals):
        if not len(eq):return None
        return pick(eq[vals[eq]==vals[eq].min()],peak,total)
    c=best(cash)
    h=best(peak) if y is None else pick(eq[(peak[eq]==peak[y])&(g.pfd[eq]==g.pfd[eq[peak[eq]==peak[y]]].min())],peak,total)
    lab=lambda a:'' if a is None else code(g.X[a])
    diff=lambda a,b:a is not None and b is not None and g.a[a]!=g.a[b]
    vote=lambda a,b:diff(a,b) and not np.array_equal(A[g.a[a],:2],A[g.a[b],:2])
    return dict(source=lab(x),before=len(valid),after=len(eq),friction=len(fr),raw=lab(z),stable=lab(y),relaxed=lab(t),cost=lab(c),pfd_tie=lab(h),
     unstable=z is not None and r[z]>tol,lost=z is not None and y is None,changed=y is not None and z!=y,arch=diff(z,y),vote=vote(z,y),cost_change=c!=y,cost_arch=diff(c,y),tie_change=h!=y,tie_arch=diff(h,y),fr_change=y!=t,fr_arch=diff(y,t),
     initial_cost=cash[x],chosen_cost=cash[y] if y is not None else None,min_cost=cash[c] if c is not None else None,raw_regret=r[z] if z is not None else None,raw_peak=peak[z] if z is not None else None,final_peak=peak[y] if y is not None else None)
def reference(P):
    rows=[];gap=[];ref=[];edges=[]
    pairs=load('agreements')
    for s,p in [(3,.001),(3,.0001),(4,.00001)]:
      for law in laws:
        g=Menu(P,s,law,p); info,i,eq,e=g.solve(details=True)
        v=e.max(1);u=e.sum(1);r=regrets(g,i,e);c=costs(g,default)
        cmp=lambda x:contrast(g,x,i,r,e,v,u,c)
        for order,first in [('ODQ',1),('DOQ',0)]:
            gaps,f=backward(g,i,e,first)
            assert code(g.X[f])==info[order]
            for stage,(n,t,m,b) in zip(order[::-1]+'A',gaps):
                gap.append(dict(p=p,law=law,order=order,stage=stage,nodes=n,tied_alternatives=t,gap=m,positive=b))
            ref.append(dict(p=p,law=law,order=order,**cmp(f)))
        for x in eq:rows.append(dict(p=p,law=law,**cmp(x)))
    b=pd.DataFrame(rows);a=pd.DataFrame(gap);d=pd.DataFrame(ref)
    m=pairs.merge(b,on=['p','law','source'],validate='many_to_one')
    assert len(b)==119 and len(m)==387 and b.after.sum()==387
    assert (m.loc[m.selected,'destination']==m.loc[m.selected,'stable']).all()
    for name,z in [('review_reference',d),('review_gaps',a),('review_starts',b),('review_edges',m)]:z.to_csv(OUT/(name+'.csv'),index=False)
    print(a.query('order=="ODQ"').to_string(index=False))
    print(d.query('order=="ODQ"').to_string(index=False))
    for z in [b,b[b.after>0],m]:print(len(z),z.select_dtypes('bool').sum().to_dict(),flush=True)
def worker(job):
    P,s,p,law,tag=job
    g=Menu(P,s,law,p);b=load('grid_'+tag+'_'+law)
    out=[]
    for j,z in b.iterrows():
        params=[z[k] for k in labels]
        e,ok=g.model(params);i=np.flatnonzero(ok);v=e.max(1);u=e.sum(1);r=regrets(g,i,e);c=costs(g,params)
        assert len(i)==z.feasible and (r[i]<=tol).sum()==z.n_eq
        for order in ['ODQ','DOQ']:
            x=g.id[z[order]];a=contrast(g,x,i,r,e,v,u,c)
            assert a['after']==z[order+'_strict']
            if a['after']:assert a['stable']==z[order+'_improved']
            out.append(dict(p=p,law=law,order=order,setting=j,**a))
    return pd.DataFrame(out)
if __name__=='__main__':
    import multiprocessing as mp
    P=readrisk();reference(P)
    jobs=[(P,s,p,l,t) for s,p,t in [(3,.001,'loose'),(3,.0001,'3'),(4,.00001,'4')] for l in laws]
    with mp.Pool(6) as pool:
        z=pd.DataFrame([row for d in pool.map(worker,jobs) for row in d.to_dict('records')])
    assert len(z)==26244
    z.to_csv(OUT/'review_grid.csv',index=False)
    for order,d in z.groupby('order'):
        print(order,len(d),(d.before>0).sum(),(d.after>0).sum(),d.select_dtypes('bool').sum().to_dict())
