"""Additional decision results: shortlist, cost-sharing bargaining, master switching curve."""
from solve import *
import pandas as pd

def shared_budget(ref,c,f,cap=CAP,hcap=HOURS):
 # Physical hours floors remain, financial transfers are nonnegative net cost allocations.
 h=c['hrs']/hcap;h[...,2]=np.maximum(h[...,2],c['review']/QH_CAP);head=np.maximum(0,ref-h)
 slack=np.sum(ref*cap)-c['W'];avail=np.minimum(np.maximum(slack,0),np.sum(head*cap,axis=-1))
 # maximise product of gains g_i with g_i<=ref_i-hours_i, sum cap_i*g_i<=slack.
 # KKT gives cap_i*g_i=min(cap_i*head_i,t). Solve t by exact 3-coordinate water-filling.
 limits=np.sort(head*cap,axis=-1);a,b,d=np.moveaxis(limits,-1,0);t=np.where(avail<=3*a,avail/3,np.where(avail<=a+2*b,(avail-a)/2,avail-a-b));gain=np.minimum(head,t[...,None]/cap)
 valid=f&(slack>1e-9)&(gain>1e-12).all(-1);prodg=np.where(valid,np.prod(gain,axis=-1),-np.inf)
 if not valid.any():return None
 i=np.unravel_index(np.argmax(prodg),f.shape);post=ref-gain[i];net=cap*post;W=c['W'][i];# if workload floors bind, remove surplus monetary allocation; does not raise burden
 net*=W/net.sum();actual=np.maximum(net/cap,h[i]);g=ref-actual
 assert abs(net.sum()-W)<1e-7 and (g>0).all() and (actual<=post+1e-10).all()
 return float(np.prod(g)),i,net,actual

def run():
 D,O,nom,scs=load();sc=scs['robust'];cs={a:costs(a,D,O,nom[a]) for a in ARCH};base={a:base_gate(a,sc[a],cs[a],O,REF) for a in ARCH};br=pd.read_csv(OUT/'bargaining.csv');rr=[];short=[];spread=[];strict=[]
 for p in TARGETS:
  fs={a:base[a]&(sc[a][:,:,SM['pfd']][:,:,None]<=p*(1-REF['reserve'])) for a in ARCH};least=global_pick(fs,cs);w0=cs[least[0]]['W'][least[1]] if least else np.inf;f10={a:f&(cs[a]['W']<=1.1*w0+1e-7) for a,f in fs.items()};fr=frontier(f10,cs)
  if fr:
   a,i=min(fr,key=lambda z:(cs[z[0]]['spread'][z[1]],cs[z[0]]['peak'][z[1]],cs[z[0]]['W'][z[1]]));spread.append(dict(target=p,criterion='minimum_spread_in_10pct_budget',**record(a,i,D,O,nom,sc,cs[a])))
  # Top three architecture-specific compromises; separately mark actual membership in common budget.
  vv=[]
  for a,f in fs.items():
   if not f.any():continue
   c=cs[a];i0=pick(f,c);i=pick(f&(c['W']<=1.1*c['W'][i0]+1e-7),c,'peak');vv.append((a,i,c['peak'][i]))
  for rank,(a,i,z) in enumerate(sorted(vv,key=lambda x:(x[2],cs[x[0]]['W'][x[1]]))[:3],1):short.append(dict(target=p,rank=rank,local_10pct_budget=True,within_global_10pct_budget=int(cs[a]['W'][i]<=w0*1.1+1e-7),**record(a,i,D,O,nom,sc,cs[a])))
  refrow=br[np.isclose(br.target,p,rtol=1e-10,atol=0)].iloc[0];ref=refrow[['ref_D','ref_OM','ref_Q']].to_numpy(float);best=None
  for a,f in fs.items():
   z=shared_budget(ref,cs[a],f)
   if z is not None and (best is None or z[0]>best[0]):best=(*z,a)
  if best:
   value,i,net,post,a=best;cost=cs[a]['vals'][i];tr=net-cost;row=dict(target=p,reference_architecture=refrow.reference_architecture,Nash_product=value,ref_D=ref[0],ref_OM=ref[1],ref_Q=ref[2],post_D=post[0],post_OM=post[1],post_Q=post[2],D_transfer=tr[0],OM_transfer=tr[1],Q_transfer=tr[2],post_peak=post.max(),post_spread=post.max()-post.min(),**record(a,i,D,O,nom,sc,cs[a]));rr.append(row)
  else:rr.append(dict(target=p,architecture='none',reference_architecture=refrow.reference_architecture,Nash_product=0,ref_D=ref[0],ref_OM=ref[1],ref_Q=ref[2]))
 write('bargaining_budget_sharing',rr);write('shortlist',short);write('best_spread',spread)
 # Full master selection under peak, cost and strict-balance criteria at 81 ceilings.
 dense=[]
 for p in np.geomspace(1e-2,1e-6,81):
  fs={a:base[a]&(sc[a][:,:,SM['pfd']][:,:,None]<=p*(1-REF['reserve'])) for a in ARCH};least,bal,_=balance(fs,cs,.1,.15);w0=cs[least[0]]['W'][least[1]] if least else np.inf;f10={a:f&(cs[a]['W']<=1.1*w0+1e-7) for a,f in fs.items()};mm=global_pick(f10,cs,'peak')
  for typ,z in [('least_cost',least),('minimax_10pct',mm),('strict_balance',bal)]:dense.append(dict(target=p,criterion=typ,**(record(z[0],z[1],D,O,nom,sc,cs[z[0]]) if z else {'architecture':'none'})))
 write('dense_selection',dense)
 # CCF component and burden metrics for shortlisted selected solutions already in CSVs.
 # Constraint validation for all reference selections and transfer outcomes.
 checks=[]
 for nm in ['principal','shortlist','bargaining_budget_sharing']:
  df=pd.read_csv(OUT/(nm+'.csv'))
  for _,r in df[df.architecture!='none'].iterrows():
   a=next(a for a in ARCH if name(a)==r.architecture);i=(int(r.D_id),int(r.O_id),int(r.Q_id));ok=bool(base[a][i] and sc[a][i[0],i[1],SM['pfd']]<=r.target*.9+1e-14);checks.append(dict(test='reference_constraint_'+nm,architecture=r.architecture,error=int(not ok),passed=int(ok)))
   if nm=='bargaining_budget_sharing':
    err=abs(r.D_transfer+r.OM_transfer+r.Q_transfer);checks.append(dict(test='budget_balance',architecture=r.architecture,error=err,passed=int(err<1e-6)))
 write('decision_checks',checks);print('extension',len(rr),len(short),len(dense),sum(x['passed'] for x in checks),len(checks),flush=True)
if __name__=='__main__':run()
