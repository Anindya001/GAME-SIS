from model import *
from pathlib import Path
import time
ROOT=Path(__file__).parent; OUT=ROOT/'results';OUT.mkdir(exist_ok=True)
SCREEN=['pfd','str','outage','mission_lb','availability','mttr','restoration24','channel_R1y','maintenance_events','degraded']; SM={m:i for i,m in enumerate(SCREEN)}
MIN={'mission_lb','availability','restoration24','channel_R1y'}
def compute(ref=False):
 D,O=menus(ref);family=[[a for a in ARCH if a[1]==1],[a for a in ARCH if a[1]>1 and not a[3]],[a for a in ARCH if a[3]]];nom={};scdata={g:{} for g in ['robust','low_CCF','high_CCF']};start=time.time()
 for sc in SC:
  for archs in family:
   ph=physics_group(D,O,archs,sc)
   for a,z in ph.items():
    if sc[0]=='nominal':nom[a]=z;continue
    w=z[:,:,[MI[m] for m in SCREEN]]
    for group in ['robust','low_CCF' if sc[2]<1 else 'high_CCF']:
     if a not in scdata[group]:scdata[group][a]=w.copy()
     else:
      x=scdata[group][a]
      for i,m in enumerate(SCREEN):x[:,:,i]=np.minimum(x[:,:,i],w[:,:,i]) if m in MIN else np.maximum(x[:,:,i],w[:,:,i])
   del ph
  print('scenario',sc[0],f'{time.time()-start:.1f}s',flush=True)
 for a,z in nom.items():
  for i,m in enumerate(SCREEN):scdata['robust'][a][:,:,i]=(np.minimum if m in MIN else np.maximum)(scdata['robust'][a][:,:,i],z[:,:,MI[m]])
 dd={'D':D,'O':O}
 for a in ARCH:
  dd['nom_'+name(a)]=nom[a]
  for g in scdata:dd[g+'_'+name(a)]=scdata[g][a]
 np.savez_compressed(OUT/('physics_refined.npz' if ref else 'physics.npz'),**dd)
 print('cached',len(D),len(O),len(ARCH),time.time()-start,flush=True)
if __name__=='__main__':
 import sys
 compute('--refine' in sys.argv)
