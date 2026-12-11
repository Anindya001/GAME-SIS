"""Cost-ordered coupled check of additive-admissible static 2oo3/2oo4 candidates.
This finds the least-cost passing candidate in the restricted additive-admitted
set for each of these two architectures; it does not admit prior rejections.
"""
from collaborative_design import ROOT,pm,s,feasible,rec,build_menu
from coupled import cycle_pfd
import numpy as np
import pandas as pd

def main():
    data=build_menu(return_lco=True,extended=True);D,O,aa,nom,w,c0,g,lc=data
    rows=[];attempts=[]
    for sil,p in [(3,1e-4),(4,1e-5)]:
        fs,c=feasible(data,p,sil,'1H')
        for a in [(2,3,0,0),(2,4,0,0)]:
            f=fs[a];cc=c[a];ix=np.argwhere(f);ix=ix[np.argsort(cc['W'][tuple(ix.T)],kind='stable')];seen=set()
            for i in ix:
                i=tuple(i);di,oi,qi=i;d=(*D[di,:3],0.);o=tuple(O[oi]);key=(d,o)
                if key in seen:continue
                seen.add(key)
                vals=[max(cycle_pfd(a,d,o,j,.99,1e-4,struct,True) for j in range(len(pm.SC))) for struct in (False,True)]
                passes=max(vals)<=.9*p
                attempts.append(dict(sil=sil,target=p,architecture=pm.name(a),D_id=di,O_id=oi,Q_id=qi,cost=cc['W'][i],all_leg=vals[0],pair_all_leg=vals[1],passes=passes))
                if passes:
                    rows.append(rec(data,c,(a,i),sil=sil,target=p,route='1H',coupled_all_leg=vals[0],coupled_pair_all_leg=vals[1],checked=len(seen)))
                    print(sil,pm.name(a),cc['W'][i],vals,'checked',len(seen),flush=True);break
            else:print(sil,pm.name(a),'no passing candidate',flush=True)
    pd.DataFrame(rows).to_csv(ROOT/'data'/'collab_shortlist.csv',index=False)
    pd.DataFrame(attempts).to_csv(ROOT/'data'/'collab_shortlist_attempts.csv',index=False)
if __name__=='__main__':main()
