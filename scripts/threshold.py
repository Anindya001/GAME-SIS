"""Full bounded-menu planning with imperfect test returns, a CCF floor and an LCO gate."""
import numpy as np
import pandas as pd
from pathlib import Path
import solve as s
import physical_model as pm
from governance import sequential,sequential_checked
from compute_physics import MIN,SCREEN,SM
E=Path(__file__).resolve().parents[1]/'data'
def build_menu(return_lco=False, extended=False):
    D,O=pm.menus(); did=np.flatnonzero((D[:,0]>= (3e-7 if extended else 1e-6)) & (D[:,1]<= (0.99 if extended else .8)));oid=np.flatnonzero(O[:,1]>=3)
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
    data = (D, O, aa, nom, worst, c, gates)
    return (*data, lc) if return_lco else data

def run():
    D, O, aa, nom, worst, c, gates = build_menu()
    rows=[];trace=[]
    for p in pm.TARGETS:
        fs={a:gates[a]&(worst[a][:,:,SM['pfd'],None]<=p*.9) for a in aa}
        z=s.global_pick(fs,c)
        if not z:continue
        w0=c[z[0]]['W'][z[1]]
        for a,f in fs.items():
            if not f.any():continue
            cc=c[a];w=cc['W']
            i=sequential(f,cc);assert i==sequential_checked(f,cc)
            d,o,q=i
            m0=w[f].min()
            m1=w[d][f[d]].min()
            m2=w[d,o][f[d,o]].min()
            vals=[m0-w0,m1-m0,m2-m1,w[i]-m2]
            assert min(vals)>-1e-8 and abs(sum(vals)-(w[i]-w0))<1e-7
            fc=f&(w<=1.1*w0+1e-7)
            inside=sequential(fc,cc);assert inside==sequential_checked(fc,cc)
            rows.append(dict(target=p,architecture=pm.name(a),W0=w0,seq_cost=w[i],seq_peak=cc['peak'][i],epsilon=w[i]/w0-1,arch_gap=vals[0],design_gap=vals[1],maintenance_gap=vals[2],qualification_gap=vals[3],precommit_cost=w[inside] if inside else np.nan,precommit_peak=cc['peak'][inside] if inside else np.nan,seq_bsum=cc['bsum'][i],precommit_bsum=cc['bsum'][inside] if inside else np.nan))
            for label,idx in [('cheapest_global',z[1] if a==z[0] else None),('cheapest_this_arch',s.pick(f,cc)),('sequential',i),('binding_cap',inside)]:
                if idx is not None:
                    trace.append(dict(target=p,kind=label,**s.record(a,idx,D,O,nom,worst,cc)))
    pd.DataFrame(rows).to_csv(E/'threshold.csv',index=False)
    pd.DataFrame(trace).to_csv(E/'decisions.csv',index=False)
if __name__=='__main__':run()
