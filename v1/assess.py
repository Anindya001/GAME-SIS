"""Compute paired sensitivity, technology subsets, nominal action records and check ties."""
from game import *
def identity(i):return '-'.join(map(str,i))
def pickref(i):return (max(E[i]),sum(E[i]),*i)
def seq(order,free):
    # At a decision node, each off-path action may receive its least attractive
    # continuation among the optimal continuations of its child subgame.
    levels=[0]+['ADOQ'.index(t) for t in order]
    possibles=list(E)
    for depth in [3,2,1]:
        j=levels[depth]
        nodes={}
        for x in possibles:
            nodes.setdefault(tuple(x[t] for t in levels[:depth]),{}).setdefault(x[j],[]).append(x)
        possibles=[]
        for node in nodes.values():
            if not free:
                possibles.append(min((c[0] for c in node.values()),key=lambda i:(E[i][j-1],i[j])))
            else:
                worst=min(max(E[i][j-1] for i in c) for c in node.values())
                possibles.extend(i for c in node.values() for i in c if E[i][j-1]<=worst)
    # Owner keeps the specified complete lexicographic rule across votes.
    threshold=min(max(pickref(i) for i in possibles if i[0]==a) for a in {x[0] for x in possibles})
    return sorted(i for i in possibles if pickref(i)<=threshold)
risk=readrisk()
rows=[];details=[];ties=[];tech=[];nominals=[];pairs=[]
for tag,case,p in [('loose',3,1e-3),('3',3,1e-4),('4',4,1e-5)]:
    grids=[]
    for law in laws:
        df=pd.read_csv(OUT/f'grid_{tag}_{law}.csv',float_precision='round_trip')
        for field in ['ODQ_improved_vote','ODQ_improved']:
            if field not in df:df[field]=np.nan
        grids.append(df)
        assert len(df)==3**7 and not df.duplicated(labels).any()
        same=df[(df[labels]==1).all(axis=1)].iloc[0]
        cfg=dict(case=case,law=law,target=p)
        rows.append(dict(**cfg,grid=len(df),best_2oo3=sum(df.vote=='2oo3'),best_2oo4=sum(df.vote=='2oo4'),
                         DOQ_strict=sum(df.DOQ_strict>0),ODQ_strict=sum(df.ODQ_strict>0),
                         ODQ_no_plan=sum(df.ODQ_weak==0),ODQ_change=sum((df.ODQ_vote!=df.ODQ_improved_vote)&(df.ODQ_strict>0)),
                         ODQ_margin_0_5pp=sum(df.ODQ_sigma>=.005),DOQ_equals_best=sum(df.DOQ==df.best),
                         gap_positive=sum(df.gap_pp>1e-9),max_gap_pp=df.gap_pp.max()))
        g=Menu(risk,case,law,p)
        res,ix,eq,e=g.solve(details=True)
        nominals.append(res)
        for key in ['best','ODQ','DOQ','joint','ODQ_accepted','DOQ_accepted','ODQ_improved','DOQ_improved','A_selection']:
            if key not in res:continue
            assert res[key]==same[key]
            i=g.id[res[key]]
            a,d,o,q=g.X[i]
            details.append(dict(**cfg,rule=key,id=res[key],vote=names[a],rate=D[d,0],dc=D[d,1],
                ccf=D[d,2],modular=D[d,3],full_y=O[o,0],surveillance_m=O[o,1],partial_m=O[o,2],
                enhanced=O[o,3],fast=O[o,4],stock=O[o,5],online=O[o,6],assisted=q,
                hD=g.base[i,0],hO=g.base[i,1],hQ=g.base[i,2],review=g.review[i],
                eD=e[i,0],eO=e[i,1],eQ=e[i,2],peak=e[i].max(),PFD=g.pfd[i],stable=int(i in eq)))
        # Independent tree traversal with all tied follower continuations.
        E={tuple(map(int,g.X[i])):tuple(e[i]) for i in ix}
        for order in ['DOQ','ODQ']:
            assert identity(seq(order,False)[0])==res[order]
            for ref in seq(order,True):
                gains=np.array(E[ref])-e[eq]
                strict=eq[gains.min(1)>tol]
                best=min((tuple(g.X[k]) for k in strict),key=pickref,default=None)
                ties.append(dict(**cfg,order=order,ref=code(ref),strict=len(strict),preferred=code(best) if best else ''))
        for min_rate,max_dc in [(3e-7,.99),(1e-6,.99),(3e-7,.9),(1e-6,.9),(1e-6,.8)]:
            restrict=risk.copy()
            restrict[:,(D[:,0]<min_rate)|(D[:,1]>max_dc),:]=np.nan
            tech.append(dict(rate_floor=min_rate,max_dc=max_dc,**Menu(restrict,case,law,p).solve()))
        print(tag,law,rows[-1],flush=True)
    a,b=grids
    assert a[labels].equals(b[labels])
    yes=(a.ODQ_strict>0)&(b.ODQ_strict>0)
    for level in [tol,.0001,.001,.0025,.005,.01]:
        both=(a.ODQ_sigma>=level)&(b.ODQ_sigma>=level)
        consistent=both&(a.ODQ_improved==b.ODQ_improved)&(a.ODQ==b.ODQ)
        selected=0
        if tag=='loose':
            cols=['ODQ_gain_'+i for i in 'DOQ']
            selected=(consistent&(a[cols].min(1)>=level)&(b[cols].min(1)>=level)).sum()
        pairs.append(dict(case=case,target=p,minimum_gain=level,
            any_quadratic=(a.ODQ_sigma>=level).sum(),any_exponential=(b.ODQ_sigma>=level).sum(),
            both_have_option=both.sum(),same_selected_clears_margin=selected,
            same_vote_before_participation=(a.vote==b.vote).sum()))
for title,records in [('overview',rows),('paired_margins',pairs),('nominal',nominals),('plans',details),('tie_options',ties),('technology',tech)]:
    pd.DataFrame(records).to_csv(OUT/(title+'.csv'),index=False)
