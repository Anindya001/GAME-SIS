"""Separate sorted-group solution for nominal, single-factor and corner checks."""
from game import *
risk=readrisk()
checks=[]
for tag,case,p in [('3',3,1e-4),('4',4,1e-5),('loose',3,.001)]:
    for law in laws:
        g=Menu(risk,case,law,p)
        tab=pd.read_csv(OUT/f'grid_{tag}_{law}.csv',float_precision='round_trip')
        keep=(tab[labels]!=1).sum(1)
        for i,r in tab[(keep<=1)|tab.index.isin([0,2186,150,1635])].iterrows():
            pars=tuple(r[labels])
            e,ok=g.model(pars)
            frame=pd.DataFrame(g.X[ok],columns=list('ADOQ'))
            for j,c in enumerate('DOQ'):frame['e'+c]=e[ok,j]
            frame['peak']=e[ok].max(1)
            frame['total']=e[ok].sum(1)
            rank=['peak','total','A','D','O','Q']
            z=frame.sort_values(rank)
            def identify(f):return code(f.iloc[0][list('ADOQ')])
            flags=np.ones(len(z),bool)
            for c in 'DOQ':
                group=[j for j in 'ADOQ' if j!=c]
                flags &= (z['e'+c]-z.groupby(group)['e'+c].transform('min')<=tol).to_numpy()
            stable=z[flags]
            assert identify(z)==r.joint and identify(stable)==r.best
            assert (len(z),len(stable))==(r.feasible,r.n_eq)
            for order in ['DOQ','ODQ']:
                b=frame
                for step in [2,1,0]:
                    c=order[step]
                    hist=['A']+list(order[:step])
                    b=b.sort_values(hist+['e'+c,c]).drop_duplicates(hist)
                b=b.sort_values(rank)
                assert identify(b)==r[order]
                cols=['eD','eO','eQ']
                delta=(b.iloc[0][cols].to_numpy(float)-stable[cols].to_numpy()).min(1)
                for t,m,name in [('strict',delta>tol,'improved'),('weak',delta>=-tol,'accepted')]:
                    assert m.sum()==r[order+'_'+t]
                    if m.any():assert identify(stable[m])==r[order+'_'+name]
            checks.append(dict(case=case,law=law,target=p,grid_row=i,feasible=len(z),equilibria=len(stable)))
        print(tag,law,'verified',flush=True)
pd.DataFrame(checks).to_csv(OUT/'decision_checks.csv',index=False)
print('Verified',len(checks),'cases')
