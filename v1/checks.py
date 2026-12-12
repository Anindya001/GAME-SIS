"""Recompute the decision comparisons on the archived grid. Run after reproduce.py."""
from game import *
from study10 import regrets
from review12 import backward
import json, multiprocessing as mp
from collections import Counter
folder=BASE/'r13_checks'
folder.mkdir(exist_ok=True)
def write(name,d):
 (folder/(name+'.json')).write_text(json.dumps(d,indent=2,default=lambda v:v.item(),allow_nan=False)+'\n')
def read(n):return pd.read_csv(OUT/(n+'.csv'),float_precision='round_trip')
def plan(g,i):return code(g.X[i]) if i is not None else ''
def vote(x):return tuple(A[int(x.split('-')[0]),:2]) if x else None
def filt(g,i,w,x,eps=0):
 c=i[(w[x]-w[i]).min(1)>tol]
 c=c[regrets(g,i,w)[c]<=eps+tol]
 return [plan(g,j) for j in c]
def history(P,law):
 g=Menu(P,3,law,.001);inf,i,eq,w=g.solve(details=True)
 x=g.id[inf['ODQ']];a=i;st=[];pairs=[]
 for keys,j in [(g.groups[2],2),(g.parents[1],0),(g.a,1),(g.a*0,-1)]:
  v=w[:,j] if j>=0 else w.max(1)
  sel=first_min(a,keys,v) if j>=0 else np.array([pick(a,v,w.sum(1))])
  ix=np.zeros(len(keys),bool);ix[sel]=True;alts=a[~ix[a]]
  lookup=np.full(max(keys)+1,-1);lookup[keys[sel]]=sel
  win=lookup[keys[alts]];gap=v[alts]-v[win]
  path=keys[alts]==keys[x]
  k=gap.min();kp=gap[path].min() if path.any() else None
  st.append(dict(mover='DOQA'[j],gap=k,path=kp))
  for z in np.flatnonzero(gap==k):pairs.append((k,j,win[z],alts[z],path[z]))
  a=sel
 k=min(t[0] for t in pairs);kp=min(t['path'] for t in st if t['path'] is not None)
 rho=read('radii').set_index('law').loc[law,'radius']
 hits=[]
 for gap,j,m,n,on in pairs:
  if gap!=k:continue
  u=w.copy();u[m,j]+=k/2+1e-9;u[n,j]-=k/2+1e-9
  _,f=backward(g,i,u,1)
  def desc(y):
   b,d,o,q=g.X[y]
   return dict(id=plan(g,y),architecture=names[b],D=D[d].tolist(),O=O[o].tolist(),Q=q,w=w[y].tolist())
  hits.append(dict(on_path=on,mover='DOQA'[j],chosen=desc(m),other=desc(n),delta=k/2+1e-9,fallback=plan(g,f),changed=f!=x,strict=filt(g,i,u,f)))
 return dict(law=law,stages=st,original=plan(g,x),agreement=filt(g,i,w,x),kappa=k,kappa_path=kp,rho_z=rho,guarantee=min(rho,k/2),path_comparison=min(rho,kp/2),attaining=hits)
def block(job):
 P,s,p,l,tag=job;g=Menu(P,s,l,p);rows=read('grid_'+tag+'_'+l)
 blocked=Counter();mins=Counter();only=Counter();stats=[];cases=[]
 base=read('review_grid').query("order=='ODQ' and p==@p and law==@l").fillna('').set_index('setting')
 for z in rows.itertuples():
  par=tuple(getattr(z,t) for t in labels)
  w,ok=g.model(par);i=np.flatnonzero(ok);assert len(i)==z.feasible
  d=g.id[z.DOQ];a=i[i!=d];gain=w[d]-w[a]
  margin=gain.min(1);best=margin.max();assert best<=tol
  b=a[margin>=best-tol]
  peak=w.max(1);total=w.sum(1)
  bestid=pick(b,peak,total)
  def blockers(y):return ''.join(c for j,c in enumerate('DOQ') if y[j]<=tol) or 'none'
  blocked[blockers(w[d]-w[bestid])]+=1
  mins[blockers(w[d]-w[i].min(0))]+=1
  only[blockers(w[d]-w[i].min(0))=='none']+=1
  stats.append([z.Index,z.DOQ,plan(g,bestid),best,blockers(w[d]-w[bestid])])
  r=base.loc[z.Index];x=g.id[z.ODQ];assert z.ODQ==r.source
  cand=i[(w[x]-w[i]).min(1)>tol];assert len(cand)==r.before
  if not len(cand):continue
  def choose(a):return plan(g,pick(a,peak,total))
  assert choose(cand)==r.raw
  if r.vote or r.lost:
   rg=regrets(g,i,w)
   assert choose(cand[rg[cand]<=tol])==r.stable and choose(cand[rg[cand]<=.005+tol])==r.relaxed
  if r.vote:
   y=g.id[r.raw];actions=[]
   for j,c in enumerate('DOQ'):
    sel=i[g.groups[j][i]==g.groups[j][y]]
    h=sel[w[sel,j].argmin()]
    actions.append(dict(player=c,to=plan(g,h),regret=w[y,j]-w[h,j],D=D[g.X[h,1]].tolist()))
   cases.append(dict(setting=z.Index,parameters=par,source=r.source,raw=r.raw,stable=r.stable,relaxed=r.relaxed,reverted=vote(r.raw)==vote(r.relaxed),actions=actions))
 return dict(law=l,p=p,blocked=blocked,at_minimum=mins,rows=stats),cases
def groups(df,keys):return df.groupby(keys).size().reset_index(name='count').to_dict('records')
def main():
 P=readrisk();hist=[history(P,l) for l in laws];write('A2',hist)
 for t in hist:print(t['law'],t['stages'],len(t['attaining']),t['attaining'][0],flush=True)
 v=read('review_grid').query("order=='ODQ'").fillna('');u=read('review_starts').fillna('')
 for df in [v,u]:
  assert ((df.stable!='')&(df.raw.map(vote)!=df.stable.map(vote))).equals(df.vote)
 write('A4',{k:dict(pairs=groups(df[df.vote],['law','p','raw','stable']),origins=groups(df[df.vote],['law','p','source','raw','stable'])) for k,df in [('grid',v),('incumbent',u)]})
 jobs=[(P,s,p,l,t) for s,p,t in [(3,.001,'loose'),(3,.0001,'3'),(4,.00001,'4')] for l in laws]
 with mp.Pool(6) as pool:out=pool.map(block,jobs)
 cc=[c for b,cs in out for c in cs]
 bsum=sum((a['blocked'] for a,c in out),Counter());msum=sum((a['at_minimum'] for a,c in out),Counter())
 print(bsum,msum,flush=True)
 assert sum(bsum.values())==13122
 write('A3',dict(rule='Among distinct feasible rivals maximise minimum gain, within 1e-12. Then minimise peak, total and index. Blockers have gain <= 1e-12.',columns=['setting','fallback','rival','best_min_gain','blockers'],blocked=bsum,at_minimum=msum,sets=[a for a,c in out]))
 fr=v.relaxed!='';ex=v.stable!='';raw=v.raw!=''
 q=read('review_reference').query('p==0.0001')
 assert not q.friction.any()
 vals=dict(epsilon=.005,n_strict_tol=fr.sum(),n_restored=(fr&~ex).sum(),n_vote_diff_vs_exact=(fr&ex&(v.relaxed.map(vote)!=v.stable.map(vote))).sum(),n_vote_diff_vs_unfiltered=(fr&raw&(v.relaxed.map(vote)!=v.raw.map(vote))).sum(),n_30_reverted=sum(c['reverted'] for c in cc),triggering_regrets=[a['regret'] for a in next(c for c in cc if c['parameters']==(.75,.75,1,.8,.8,1,1.2))['actions'] if a['regret']>tol])
 print(vals)
 write('A1',dict(**vals,restored=groups(v[fr&~ex],['law','p']),lost=groups(v[v.lost],['law','p']),reference_restored_at_1e4=0,cases=cc))
if __name__=='__main__':main()
