"""Regenerate the RAMS, maintenance and annual charge inputs with R6."""
import sys, os
from pathlib import Path
import numpy as np
BASE=Path(__file__).resolve().parent
root=Path(os.environ.get('GAME_SIS_ROOT',BASE.parent/'repo')).resolve()
sys.path.insert(0,str(root/'scripts/r5'))
import engine as E
menus=E.build()
D,O,A,nom,w,cc,_,lc=menus['quadratic']
def collect(fn): return np.stack([fn(a) for a in A])
data=dict(D=D,O=O,A=A,names=[E.pm.name(a) for a in A],
          events=collect(lambda a:nom[a][:,:,E.pm.MI['maintenance_events']]),
          lco=collect(lambda a:lc[a]))
for key in ['mission_lb','availability','str','channel_R1y','restoration24']:
    data[key]=collect(lambda a:w[a][:,:,E.cd.SM[key]])
for law,m in menus.items():
    data[law]=collect(lambda a:m[5][a]['vals'])
    data['hours_'+law]=collect(lambda a:m[5][a]['hrs'])
    data['review_'+law]=collect(lambda a:m[5][a]['review'])
assert tuple(E.cd.CAP)==(35000,40000,30000)
assert tuple(E.cd.HOURS)==(6000,1200,4000) and E.pm.QH_CAP==600
np.savez_compressed(BASE/'inputs/engineering.npz',**data)
print('Input archive regenerated',flush=True)
