"""Full bounded-menu planning with imperfect test returns, a CCF floor and an LCO gate."""
import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parents[1] / _d) for _d in ("decision", "dependability")]  # run directly
import numpy as np
import pandas as pd
from pathlib import Path
import solve as s
import physical_model as pm
from governance import sequential,sequential_checked,contract
from compute_physics import MIN,SCREEN,SM
E=Path(__file__).resolve().parents[1]/'evidence'
def run():
    D,O=pm.menus(); did=np.flatnonzero((D[:,0]>=1e-6)&(D[:,1]<=.8));oid=np.flatnonzero(O[:,1]>=3)
    D,O=D[did],O[oid]
    aa=[a for a in pm.ARCH if a[1]-a[0]>=1]
    nom={};worst={};lc={};c={};gates={}
    for div in (0,1):
        arches=[a for a in aa if a[3]==div]
        for j,sc in enumerate(pm.SC):
            v=pm.physics_group(D,O,arches,sc)
            for a,z in v.items():
                w=z[:,:,[pm.MI[x] for x in SCREEN]]
                l=z[:,:,pm.MI['lco_entries']]
                if j==0:
                    nom[a]=z;worst[a]=w.copy();lc[a]=l.copy()
                else:
                    lc[a]=np.maximum(lc[a],l)
                    for k,m in enumerate(SCREEN):
                        op=np.minimum if m in MIN else np.maximum
                        worst[a][:,:,k]=op(worst[a][:,:,k],w[:,:,k])
        for a in arches:
            cc=s.costs(a,D,O,nom[a])
            charge=250000*nom[a][:,:,pm.MI['lco_entries'],None]
            cc['vals'][...,1]+=charge;cc['W']+=charge;cc['trip']=cc['trip']+charge
            cc['B'][...,1]=np.maximum(cc['vals'][...,1]/pm.CAP[1],cc['hrs'][...,1]/pm.HOURS[1])
            cc['bsum']=cc['B'].sum(-1);cc['peak']=cc['B'].max(-1);cc['spread']=np.ptp(cc['B'],axis=-1)
            cc['adm']&=(cc['peak']<=1+1e-12)
            gates[a]=s.base_gate(a,worst[a],cc,O,s.REF)&(lc[a][:,:,None]<=.001)
            c[a]=cc
    choices=[];summ=[];contracts=[];ranked=[];local=[];equity=[]
    for p in pm.TARGETS:
        fs={a:gates[a]&(worst[a][:,:,SM['pfd'],None]<=p*.9) for a in aa}
        z=s.global_pick(fs,c)
        if not z:
            summ.append((p,0,'none',np.nan,np.nan,np.nan,'none',np.nan,np.nan));continue
        w0=c[z[0]]['W'][z[1]];cap=1.1*w0
        limited={a:f&(c[a]['W']<=cap+1e-7) for a,f in fs.items()}
        a,i=s.global_pick(limited,c,'peak')
        for b,f in fs.items():
            if not f.any():continue
            ix=s.pick(f,c[b]); iy=s.pick(f&(c[b]['W']<=1.1*c[b]['W'][ix]+1e-7),c[b],'peak')
            local.append(dict(target=p,**s.record(b,iy,D,O,nom,worst,c[b])))
        fr=s.frontier(limited,c)
        fr.sort(key=lambda t:(c[t[0]]['peak'][t[1]],c[t[0]]['bsum'][t[1]],c[t[0]]['W'][t[1]]))
        for rank,(b,j) in enumerate(fr[:20],1):
            ranked.append(dict(target=p,rank=rank,**s.record(b,j,D,O,nom,worst,c[b])))
        floors=np.array([.30,.15,.40]);ex=[]
        for b,f in limited.items():
            if not f.any():continue
            ix=np.where(f);load=c[b]['B'][ix];eff=np.maximum(0,(load-floors)/(1-floors)).max(1)
            ix0=np.lexsort((c[b]['W'][ix],load.sum(1),eff))[0]
            ex.append((float(eff[ix0]),float(load.sum(1)[ix0]),float(c[b]['W'][ix][ix0]),pm.name(b)))
        eqrow=min(ex);equity.append((p,eqrow[3],eqrow[0],eqrow[2]))
        row=s.record(a,i,D,O,nom,worst,c[a]);row.update(target=p,D_id_source=did[i[0]],O_id_source=oid[i[1]],lco=lc[a][i[:2]])
        choices.append(row)
        sp=[];refs={}
        for b,f in fs.items():
            if not f.any():continue
            j=sequential(f,c[b]);assert j==sequential_checked(f,c[b])
            if c[b]['W'][j]<=cap+1e-7:sp.append((c[b]['peak'][j],c[b]['bsum'][j],c[b]['W'][j],pm.name(b)))
            en,_=s.eq(f,c[b])
            if en.any():refs[b]=np.unravel_index(np.argmax(np.where(en,c[b]['W'],-np.inf)),en.shape)
        refa=(2,3,0,0) if (2,3,0,0) in refs else z[0]
        if refa in refs:
            for cr in contract(fs[a],c[a],i,c[refa]['B'][refs[refa]]):contracts.append((p,pm.name(a),*cr))
        best=min(sp) if sp else (np.nan,np.nan,np.nan,'none')
        summ.append((p,sum(f.sum() for f in fs.values()),pm.name(a),c[a]['W'][i],c[a]['peak'][i],row['pfd'],best[3],best[0],best[2]))
    # Competing development law on the same physical menu, with fresh resource gates.
    import inspect
    source=inspect.getsource(s.costs).replace('180*r+170*r*r','1040*np.expm1(r)/np.expm1(2.)').replace('160*g+150*g*g','(160*np.log10(3.5)+150*np.log10(3.5)**2)*np.expm1(3*g)/np.expm1(3*np.log10(3.5))')
    ns=dict(vars(s));exec(source,ns)
    alt={};ag={}
    for a in aa:
        cc=ns['costs'](a,D,O,nom[a]);charge=250000*nom[a][:,:,pm.MI['lco_entries'],None]
        cc['vals'][...,1]+=charge;cc['W']+=charge
        cc['B'][...,1]=np.maximum(cc['vals'][...,1]/pm.CAP[1],cc['hrs'][...,1]/pm.HOURS[1])
        cc['bsum']=cc['B'].sum(-1);cc['peak']=cc['B'].max(-1);cc['spread']=np.ptp(cc['B'],axis=-1)
        cc['adm']&=(cc['peak']<=1+1e-12)
        ag[a]=s.base_gate(a,worst[a],cc,O,s.REF)&(lc[a][:,:,None]<=.001)
        alt[a]=cc
    effort=[]
    for p in pm.TARGETS:
        for label,gate,prices in [('quadratic',gates,c),('exponential',ag,alt)]:
            f={a:gate[a]&(worst[a][:,:,SM['pfd'],None]<=.9*p) for a in aa}
            least=s.global_pick(f,prices)
            if not least:effort.append((p,label,'none',np.nan,np.nan));continue
            cap=1.1*prices[least[0]]['W'][least[1]]
            b,j=s.global_pick({a:u&(prices[a]['W']<=cap+1e-7) for a,u in f.items()},prices,'peak')
            effort.append((p,label,pm.name(b),prices[b]['W'][j],prices[b]['peak'][j]))
    pd.DataFrame(effort,columns='target law architecture cost peak'.split()).to_csv(E/'screening_effort.csv',index=False)
    pd.DataFrame(local).to_csv(E/'screening_competitors.csv',index=False)
    pd.DataFrame(ranked).to_csv(E/'screening_pareto.csv',index=False)
    pd.DataFrame(choices).to_csv(E/'screening_planner.csv',index=False)
    pd.DataFrame(equity,columns='target excess_winner excess_peak cost'.split()).to_csv(E/'screening_equity.csv',index=False)
    pd.DataFrame(summ,columns='target feasible planner cost peak pfd sequential seq_peak seq_cost'.split()).to_csv(E/'screening_summary.csv',index=False)
    pd.DataFrame(contracts,columns='target architecture player deviations transfer fee burden min_dev strictly_participating'.split()).to_csv(E/'screening_contracts.csv',index=False)
if __name__=='__main__':run()
