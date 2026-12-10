"""Full bounded-menu planning with imperfect test returns, a CCF floor and an LCO gate."""
import numpy as np
import pandas as pd
from pathlib import Path
import solve as s
import physical_model as pm
from governance import sequential,sequential_checked,contract
from compute_physics import MIN,SCREEN,SM
E=Path(__file__).resolve().parents[1]/'data'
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
    rows=[]
    import inspect
    source=inspect.getsource(s.costs).replace('180*r+170*r*r','1040*np.expm1(r)/np.expm1(2.)').replace('160*g+150*g*g','(160*np.log10(3.5)+150*np.log10(3.5)**2)*np.expm1(3*g)/np.expm1(3*np.log10(3.5))')
    space=dict(vars(s));exec(source,space)
    scenarios=[('baseline',-1,1),('exponential',-1,1)]+[(label,i,factor) for i,label in enumerate(('design','maintenance','qualification')) for factor in (.75,1.25)]
    scenarios.extend((label,-1,scale) for label in ('test_price','qualification_price') for scale in (.5,2.))
    for label,ix,scale in scenarios:
        cap=pm.CAP.copy();hcap=pm.HOURS.copy()
        if ix>=0:cap[ix]*=scale;hcap[ix]*=scale
        cc={};fs={}
        for a in aa:
            costfn=space['costs'] if label=='exponential' else s.costs
            v=costfn(a,D,O,nom[a],cap=cap,hcap=hcap,test=scale if label=='test_price' else 1.,audit=scale if label=='qualification_price' else 1.)
            charge=250000*nom[a][:,:,pm.MI['lco_entries'],None]
            v['vals'][...,1]+=charge;v['W']+=charge
            v['B'][...,1]=np.maximum(v['vals'][...,1]/cap[1],v['hrs'][...,1]/hcap[1])
            v['B'][...,2]=np.maximum.reduce([v['vals'][...,2]/cap[2],v['hrs'][...,2]/hcap[2],v['review']/(600*(scale if ix==2 else 1.))])
            v['bsum']=v['B'].sum(-1);v['peak']=v['B'].max(-1)
            v['adm']=(v['peak']<=1+1e-12)&((O[None,:,6,None]==0)|(a[1]>a[0]))
            fs[a]=s.base_gate(a,worst[a],v,O,s.REF)&(lc[a][:,:,None]<=.001)&(worst[a][:,:,SM['pfd'],None]<=.0009)
            cc[a]=v
        first=s.global_pick(fs,cc)
        if first is None:
            rows.append((label,scale,np.nan,np.nan,np.nan,'none'));continue
        w0=cc[first[0]]['W'][first[1]];seq=[]
        for a,f in fs.items():
            if f.any():
                j=sequential(f,cc[a]);assert j==sequential_checked(f,cc[a])
                seq.append((cc[a]['W'][j],pm.name(a)))
        price,arch=min(seq)
        rows.append((label,scale,w0,price,price/w0-1,arch))
    pd.DataFrame(rows,columns='case capacity_scale W0 seq_cost epsilon architecture'.split()).to_csv(E/'sensitivity.csv',index=False)
if __name__=='__main__':run()
