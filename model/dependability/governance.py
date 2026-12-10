"""Owner, engineering, operations and qualification game on the bounded R6 physical screen."""
from pathlib import Path
import inspect
import numpy as np
import pandas as pd
import solve as s
from extended import shared_budget
from model import ARCH, CAP, HOURS, QH_CAP, TARGETS, name
E=Path(__file__).resolve().parents[1]/'evidence'

def sequential(f,c):
    # Resolve exact cost/burden ties by declared lower menu ID at every node.
    dd,oo,qq=np.where(f)
    if not len(dd): return None
    ix=(dd,oo,qq)
    for player in (2,1,0):
        parents=[ix[1],ix[0]] if player==2 else [ix[0]] if player==1 else []
        order=np.lexsort(tuple([ix[player],c['vals'][ix][:,player],c['B'][ix][:,player]]+parents))
        if parents:
            new=np.r_[True,np.any(np.diff(np.array(parents)[:,order],axis=1)!=0,axis=0)]
            order=order[new]
        else: order=order[:1]
        ix=tuple(x[order] for x in ix)
    return tuple(int(x[0]) for x in ix)

def sequential_checked(f,c):
    # Independent scalar backward induction. A follower sees the preceding choices.
    def best(ix,player):
        return min(ix,key=lambda x:(c['B'][x][player],c['vals'][x][player],x[player]))
    leads=[]
    for d in np.where(f.any(axis=(1,2)))[0]:
        replies=[]
        for o in np.where(f[d].any(axis=1))[0]:
            replies.append(best([(d,o,q) for q in np.flatnonzero(f[d,o])],2))
        leads.append(best(replies,1))
    return best(leads,0) if leads else None

def contract(f,c,i,reference):
    floors=c['hrs']/HOURS
    floors[...,2]=np.maximum(floors[...,2],c['review']/QH_CAP)
    fixed=np.zeros_like(f);fixed[i]=True
    agreement=shared_budget(reference,c,fixed)
    transfer=(agreement[2]-c['vals'][i]) if agreement else np.zeros(3)
    net=c['vals'][i]+transfer
    burden=np.maximum(floors[i],net/CAP)
    rows=[]
    for player in range(3):
        sl=list(i);sl[player]=slice(None);sl=tuple(sl)
        allowed=f[sl].copy();allowed[i[player]]=False
        raw=c['vals'][sl][allowed,player]+transfer[player]
        # A deviator pays into an owner escrow. Rebate to compliant parties.
        # On-path transfers are fixed, hence the other two players' transfers
        # do not change the deviator's own choice of response.
        fee=max(0.,float(CAP[player]*(burden[player]+1e-6)-min(raw))) if len(raw) else 0.
        after=np.maximum(floors[sl][allowed,player],(raw+fee)/CAP[player])
        assert not len(after) or np.min(after)>burden[player]
        rows.append((player,len(raw),transfer[player],fee,burden[player],float(after.min()) if len(after) else np.nan,agreement is not None))
    return rows

def run():
    D,O,nom,scs=s.load()
    mask=(D[:,0,None,None]>=1e-6)&(D[:,1,None,None]<=.8)&(O[None,:,1,None]>=3)
    c={a:s.costs(a,D,O,nom[a]) for a in ARCH}
    gate={a:s.base_gate(a,scs['robust'][a],c[a],O,s.REF)&mask for a in ARCH}
    out=[]; agreements=[]; all_spe=[]; ranking=[]; effort=[]
    # Replace only the development effort laws; match the original value at
    # u=0 and u=2, and at g=0 and g=log10(3.5) respectively.
    source=inspect.getsource(s.costs)
    spec=source.replace('180*r+170*r*r','1040*np.expm1(r)/np.expm1(2.)').replace('160*g+150*g*g','(160*np.log10(3.5)+150*np.log10(3.5)**2)*np.expm1(3*g)/np.expm1(3*np.log10(3.5))')
    ns=dict(vars(s));exec(spec,ns)
    alt={a:ns['costs'](a,D,O,nom[a]) for a in ARCH}
    bg={a:s.base_gate(a,scs['robust'][a],alt[a],O,s.REF)&mask for a in ARCH}
    for p in TARGETS:
        fs={a:gate[a]&(scs['robust'][a][:,:,s.SM['pfd'],None]<=.9*p) for a in ARCH}
        af={a:bg[a]&(scs['robust'][a][:,:,s.SM['pfd'],None]<=.9*p) for a in ARCH}
        for label,ff,cc in [('quadratic',fs,c),('exponential',af,alt)]:
            z=s.global_pick(ff,cc)
            if z:
                cap=1.1*cc[z[0]]['W'][z[1]]
                limited={a:f&(cc[a]['W']<=cap+1e-7) for a,f in ff.items()}
                a,i=s.global_pick(limited,cc,'peak')
                effort.append((p,label,name(a),cc[a]['W'][i],cc[a]['peak'][i]))
            else:effort.append((p,label,'none',np.nan,np.nan))
        least=s.global_pick(fs,c)
        if not least:continue
        w=c[least[0]]['W'][least[1]]
        limited={a:f&(c[a]['W']<=1.1*w+1e-7) for a,f in fs.items()}
        a0,i0=s.global_pick(limited,c,'peak')
        # Equity calculation: excess relative to a nominated floor, no lower-load penalty.
        floor=np.array([.30,.15,.40])
        choices=[]
        for a,f in limited.items():
            if not f.any():continue
            ix=np.where(f);b=c[a]['B'][ix]
            exc=np.maximum(0,(b-floor)/(1-floor)).max(axis=1)
            j=np.lexsort((c[a]['W'][ix],b.sum(1),exc))[0]
            choices.append((exc[j],b[j].sum(),c[a]['W'][ix][j],name(a)))
        ex=min(choices)
        # No collective cost cap on internal moves; owner admits induced outcomes within common cap.
        spe=[]
        for a,f in fs.items():
            if not f.any():continue
            i=sequential(f,c[a])
            assert i==sequential_checked(f,c[a])
            spe.append((c[a]['peak'][i],c[a]['bsum'][i],c[a]['W'][i],name(a),*i))
            all_spe.append((p,*spe[-1]))
        eligible=[r for r in spe if r[2]<=1.1*w+1e-7]
        best=min(eligible) if eligible else (np.nan,np.nan,np.nan,'none',-1,-1,-1)
        out.append((p,name(a0),c[a0]['peak'][i0],best[3],best[0],best[2],ex[3],ex[0]))
        br=pd.read_csv(s.OUT/'conditional_principal.csv')
        rr=br[(br.case=='bounded_channel_technology')&(br.target==p)&(br.criterion=='bargaining')].iloc[0]
        ref=rr[['ref_D','ref_OM','ref_Q']].to_numpy(float)
        for row in contract(fs[a0],c[a0],i0,ref):agreements.append((p,name(a0),*i0,*row))
        if p==1e-5:
            # Prioritise all bounded common-cap Pareto profiles by peak, summed load and cost.
            fr=s.frontier(limited,c)
            fr.sort(key=lambda x:(c[x[0]]['peak'][x[1]],c[x[0]]['bsum'][x[1]],c[x[0]]['W'][x[1]]))
            for rank,(a,i) in enumerate(fr,1):
                ranking.append(dict(rank=rank,**s.record(a,i,D,O,nom,scs['robust'],c[a])))
    for path,rows,cols in [('sequential_summary',out,'target planner planner_peak sequential sequential_peak sequential_cost excess_winner max_excess'),('sequential_by_arch',all_spe,'target peak sum_burden cost architecture D_id O_id Q_id'),('contracts',agreements,'target architecture D_id O_id Q_id player deviations on_path_transfer fee_CU burden min_deviation_burden strictly_participating'),('effort_laws',effort,'target law architecture cost peak')]:
        pd.DataFrame(rows,columns=cols.split()).to_csv(E/(path+'.csv'),index=False)
    pd.DataFrame(ranking).to_csv(E/'bounded_pareto.csv',index=False)
    print('Pareto front',len(ranking))
if __name__=='__main__':run()
