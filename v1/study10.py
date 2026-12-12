"""Alternative bargaining rules, exact sensitivity margins and uncertainty calculations."""
from game import *
def load(n):return pd.read_csv(OUT/(n+'.csv'),float_precision='round_trip')
def regrets(g,ix,w):
    rr=np.zeros_like(w)
    for j,k in enumerate(g.groups):
        u=np.full(int(k.max()+1),np.inf)
        np.minimum.at(u,k[ix],w[ix,j])
        rr[ix,j]=w[ix,j]-u[k[ix]]
    return rr.max(1)
def bargaining():
    menus=readrisk()
    b=[]; radii=[]
    for s,p in [(3,.001),(3,.0001),(4,.00001)]:
        for law in laws:
            g=Menu(menus,s,law,p)
            info,i,eq,w=g.solve(details=True)
            reg=regrets(g,i,w)
            assert np.array_equal(eq,i[reg[i]<=tol])
            identify=lambda x:code(g.X[x])
            peak=w.max(1); total=w.sum(1)
            for f in eq:
                valid=eq[(w[f]-w[eq]).min(1)>tol]
                if not len(valid):continue
                diff=w[f]-w[valid]
                select=lambda v:pick(valid[v==v.max()],peak,total)
                x=pick(valid,peak,total)
                n=select(diff.prod(1)); l=select(diff.min(1))
                b.append(dict(p=p,law=law,source=identify(f),options=len(valid),peak=identify(x),product=identify(n),maximin=identify(l),peak_vote=names[g.a[x]],product_vote=names[g.a[n]],maximin_vote=names[g.a[l]],peak_value=peak[x],product_peak=peak[n],smallest=min(w[f]-w[x]),max_smallest=min(w[f]-w[l])))
                if identify(f)!=info['ODQ']:continue
                assert len(valid)==1 and p==.001
                m=min(w[f]-w[x])
                alternatives=[]
                for j in range(3):
                    other=np.delete(np.arange(4),j+1)
                    k=i[(i!=x)&(g.X[i][:,other]==g.X[x,other]).all(1)]
                    y=k[np.argmin(w[k,j])]
                    alternatives.append((w[y,j]-w[x,j],j,y))
                slack,j,y=min(alternatives)
                rivals=i[(i!=f)&(i!=x)]
                gap=np.maximum(reg,(w-w[f]).max(1))
                a=rivals[gap[rivals].argmin()]
                h=gap[a]
                radius=min(m,slack,h)/2
                assert a==y and identify(y)=='2-86-165-0' and j==1 and slack==h
                v=w.copy(); k=np.argmin(w[f]-w[x]); v[f,k]=v[x,k]=(w[f,k]+w[x,k])/2
                assert (v[f]-v[x]).min()==0
                v=w.copy(); v[x,j]+=slack/2+1e-9; v[y,j]-=slack/2+1e-9
                assert regrets(g,i,v)[x]>tol
                d=h/2+1e-9
                v=np.minimum(w+d,1);v[a]=np.maximum(0,w[a]-d)
                assert regrets(g,i,v)[a]<=tol and (v[f]-v[a]).min()>tol
                radii.append(dict(law=law,consent=m,deviation=slack,separation=h,radius=radius,rivals=len(rivals),nearest=identify(a)))
    r=pd.DataFrame(radii); b=pd.DataFrame(b)
    assert np.allclose(r.radius,[.001251133958636328,.00002190900993595535],rtol=1e-11,atol=1e-14)
    assert len(b)==89 and b.options.sum()==387 and (b.options>1).sum()==72
    a=load('agreements')
    for k,count,changes in [('product',23,12),('maximin',45,14)]:
        assert (b.peak!=b[k]).sum()==count and (b.peak_vote!=b[k+'_vote']).sum()==changes
    for t in b.itertuples():
        c=a[(a.p==t.p)&(a.law==t.law)&(a.source==t.source)]
        assert len(c)==t.options and c[c.selected].destination.item()==t.peak
        gains=c[['gain_D','gain_O','gain_Q']].values
        for option,values in [(t.product,gains.prod(1)),(t.maximin,gains.min(1))]:
            assert values[c.destination.tolist().index(option)]==values.max()
    b.to_csv(OUT/'bargaining.csv',index=False);r.to_csv(OUT/'radii.csv',index=False)
    print(r.to_string(index=False))
def uncertainty():
    a=pd.read_csv(F/'scenarios.csv',float_precision='round_trip').set_index(['vote','D_even','O'])
    paired=pd.DataFrame({'agreement':a.loc['2oo3',86,181],'fallback':a.loc['2oo4',82,277]})
    paired['difference']=paired.agreement-paired.fallback
    assert (paired.difference<0).sum()==5 and (paired.difference>0).sum()==13
    assert paired.agreement.max()<paired.fallback.max()
    paired.to_csv(OUT/'paired_scenarios.csv',index_label='condition')
    rows=[]
    for o in [181,277,261,229]:
        L,S,T=O[o,:3]
        for key,val in a.loc['2oo3',86,o].items():
            rows.append(dict(action=o,full_months=int(12*L),surveillance_months=int(S) if S<T else 0,
                partial_months=int(T),scenario=int(key[1]),variant=key[2],PFD=val,ratio=val/9e-4,exceeds=val>9e-4))
    u=pd.DataFrame(rows)
    assert u.groupby('action',sort=False).exceeds.sum().tolist()==[0,2,1,0] and not u[u.scenario==0].exceeds.any()
    assert np.allclose(u.groupby('action',sort=False).PFD.max().to_numpy()*1e4,[6.4611,10.0081,9.0937,7.4174],rtol=0,atol=.000051)
    u.to_csv(OUT/'uncertainty_physical.csv',index=False)
    cells=[];paired=[]
    for law in laws:
        v=load('grid_loose_'+law)
        assert not v.duplicated(labels).any() and len(v)==2187
        v['yes']=v.ODQ_strict>0
        assert v[v.yes].ODQ_improved_vote.eq('2oo3').all()
        for (x,y),z in v.groupby(['development_F','evidence_J']):
            assert len(z)==243
            cells.append(dict(law=law,f_D=x,f_Q=y,settings=len(z),strict=z.yes.sum(),fraction=z.yes.mean()))
        for x,z in v.groupby('development_F'):
            paired.append(dict(law=law,f_D=x,settings=len(z),strict=z.yes.sum(),fallback_2oo4=(z.ODQ_vote=='2oo4').sum(),fallback_2oo3=(z.ODQ_vote=='2oo3').sum()))
        if law=='quadratic':assert (v.yes==(v.ODQ_vote=='2oo4')).all()
        else:assert v.ODQ_vote.eq('2oo4').all()
    w=pd.DataFrame(cells);p=pd.DataFrame(paired)
    assert p.strict.tolist()==[495,603,702,729,729,0]
    w.to_csv(OUT/'uncertainty_effort.csv',index=False);p.to_csv(OUT/'uncertainty_fallback.csv',index=False)
    print(p.to_string(index=False))
if __name__=='__main__':
    bargaining();uncertainty();print('R10 bargaining, perturbation and scenario checks passed.')

