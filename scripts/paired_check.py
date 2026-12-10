from pathlib import Path
import pandas as pd
import numpy as np
from coupled import cycle_pfd
from profile_validation import profile
import physical_model as pm
root=Path(__file__).resolve().parents[1]
df=pd.read_csv(root/'data/decisions.csv')
df=df[(df.target==.001)&(df.architecture=='2oo3')&(df.kind!='cheapest_this_arch')]
planner=pd.read_csv(root/'data/screening_planner.csv'); planner=planner[planner.target==.001].assign(kind='central_minimax')
rows=[]
for r in pd.concat([df,planner]).itertuples():
 a,d,o=profile(r)
 for j,sc in enumerate(pm.SC):
  screen=pm.physics_group(np.array([d]),np.array([o]),[a],sc)[a][0,0,pm.MI['pfd']]
  for variant,struct in [('homogeneous','equal'),('partial_common_shocks',True)]:
   exact=cycle_pfd(a,d,o,j,.99,1e-4,struct,True)
   rows.append((r.kind,j,variant,screen,exact))
pd.DataFrame(rows,columns=['policy','scenario','variant','screen','coupled']).to_csv(root/'data/worked_case_ctmc.csv',index=False)
