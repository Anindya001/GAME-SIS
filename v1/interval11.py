"""Fixed-menu interval tests and comparison across bargaining rules."""
from game import Menu,readrisk,OUT,np,pd
def compare():
    b=pd.read_csv(OUT/'bargaining.csv')
    b['same_architecture']=b[['peak_vote','product_vote','maximin_vote']].nunique(axis=1)==1
    b['same_plan']=b[['peak','product','maximin']].nunique(axis=1)==1
    assert b.same_architecture.sum()==73 and b.same_plan.sum()==42
    assert b[b.same_architecture].peak_vote.value_counts().to_dict()=={'2oo3':71,'2oo4':2}
    a=b[b.options>1]
    assert len(a)==72 and a.same_architecture.sum()==56 and a.same_plan.sum()==25
    row=b[(b.law=='quadratic')&(b.p==.001)&(b.source=='11-78-277-1')].iloc[0]
    assert row['product']==row.peak=='2-86-181-0' and row.maximin=='9-86-277-1'
    assert np.allclose([row.smallest,row.max_smallest],[.009984,.011986],atol=5e-7,rtol=0)
    b.to_csv(OUT/'rule_comparison.csv',index=False)
    print('Common architectures and plans',int(b.same_architecture.sum()),int(b.same_plan.sum()))
def check(g,ix,low,high,z,ref):
    consent=bool((high[z]<low[ref]).all())
    stable=True
    # Each rival at its own lower endpoint, each alternative at its upper endpoint.
    # Including self here cannot exclude a rival since low <= high.
    possible=(low<high[ref]).all(1)
    for j,k in enumerate(g.groups):
        alternatives=ix[(ix!=z)&(k[ix]==k[z])]
        if (low[alternatives,j]<high[z,j]).any():stable=False
        h=np.full(k.max()+1,np.inf)
        np.minimum.at(h,k[ix],high[ix,j])
        possible[ix]&=low[ix,j]<=h[k[ix]]
    possible[[ref,z]]=False
    n=int(possible[ix].sum())
    return dict(consent=consent,stable=stable,possible_rivals=n,unique_preserved=consent and stable and n==0)
def run():
    pfd=readrisk();rows=[]
    for law in ['quadratic','exponential']:
        g=Menu(pfd,3,law,.001)
        info,i,eq,w=g.solve(details=True)
        f=g.id[info['ODQ']];z=g.id[info['ODQ_improved']]
        for m in [0,9,10]:
            d=np.zeros_like(w)
            d[f,0]=(6 if m else 0)/(60*6000)
            d[z,0]=m/(60*6000)
            r=check(g,i,w-d,w+d,z,f)
            assert r['unique_preserved']==(law=='quadratic' or m<10)
            assert r['stable'] and r['possible_rivals']==0
            rows.append(dict(law=law,fallback_error_minutes=6 if m else 0,agreement_error_minutes=m,minimum_development_gain_minutes=(w[f,0]-w[z,0])*60*6000-(6+m if m else 0),**r))
    a=pd.DataFrame(rows);a.to_csv(OUT/'interval_uncertainty.csv',index=False)
    print(a.to_string(index=False))
if __name__=='__main__':compare();run()
