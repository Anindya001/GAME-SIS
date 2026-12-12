"""Numerical regression tests for manuscript assumptions and the reported decision rows."""
from game import *
def load(key):
    return pd.read_csv(OUT/(key+'.csv'),float_precision='round_trip')
def validate():
    I=load('incumbents');G=load('group_checks');S=load('switch_counts');D=load('diagnostic_costs')
    C=load('candidates');A0=load('agreements')
    assert len(I)==119 and I.within.sum()==0 and I.n_strict.sum()==387
    assert (I.n_strict>0).sum()==89 and len(G)==833
    assert len(A0)==387 and int(A0.selected.sum())==89 and (A0.start!=A0.end).all()
    assert (A0[['gain_D','gain_O','gain_Q']].min(axis=1)>tol).all()
    assert (G.query('size==1').strict==0).all()
    assert G.query('size==2').strict.sum()==2
    assert (G[(G.plan=='2-86-181-0')&(G.p==.001)].largest_min_gain<0).all()
    assert S.with_strict.tolist()==[20,19,23,21,4,2]
    assert S.all_moves.tolist()==[94,74,117,84,14,4]
    assert np.array_equal(S.with_strict,S.selected_2oo3+S.selected_2oo4)
    assert C[C.law=='quadratic'].movers.value_counts().to_dict()==dict(none=1,D=1,O=10,DO=16)
    assert C[C.law=='exponential'].movers.value_counts().to_dict()==dict(none=1,O=10)
    assert (C.vote=='2oo3').all() and (C[C.movers=='none'].plan=='2-86-181-0').all()
    assert load('consent').strict_before.tolist()==[28,11,0,0,0,0]
    assert len(load('decision_checks'))==114
    assert load('overview').grid.sum()==13122
    assert load('overview').gap_positive.sum()==2430
    assert np.allclose(D.diag+D.interim+D.full_only,1,rtol=0,atol=1e-12)
    assert np.allclose(D.common_diag+D.common_interim+D.common_full_only,1,rtol=0,atol=1e-12)
    assert load('paired_margins').same_selected_clears_margin.tolist()[:6]==[1098,612,612,612,513,55]
    for law in laws:
        q=load('grid_3_'+law); assert (q.same_arch_strict>0).sum()==729
        assert q.A_stable.sum()==1458 and q.loc[q.A_stable,'A_selection'].eq('2-62-37-1').all()
        f=load('grid_loose_'+law); assert f.ODQ_ref_stable.all()
    print('All R9 decision checks passed.')
if __name__=='__main__': validate()
