"""Exhaustive finite-menu cooperative, noncooperative and bargaining study."""
from pathlib import Path
from itertools import product
import csv,json,time,sys
import numpy as np
from model import *
from compute_physics import SCREEN,SM
ROOT=Path(__file__).parent;OUT=ROOT/'results';OUT.mkdir(exist_ok=True)
# All values are declared synthetic engineering assumptions, not estimates from plant data.
REF=dict(fault=1,online_required=False,mission=.99,avail=.999,strmax=.01,chR=.70,rest=.45,reserve=.1,epsilon=.10,spread=.15)
PFD_ONLY=dict(REF,fault=0,mission=0,avail=0,strmax=np.inf,chR=0,rest=0)

def write(n,rs):
 if not rs:return
 fields=list(dict.fromkeys(k for r in rs for k in r));
 with (OUT/(n+'.csv')).open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fields);w.writeheader();w.writerows(rs)

def load(ref=False):
 z=np.load(OUT/('physics_refined.npz' if ref else 'physics.npz'));D,O=z['D'],z['O'];nom={a:z['nom_'+name(a)] for a in ARCH};sc={g:{a:z[g+'_'+name(a)] for a in ARCH} for g in ['robust','low_CCF','high_CCF']};sc['nominal']={a:z0[:,:,[MI[m] for m in SCREEN]] for a,z0 in nom.items()};return D,O,nom,sc

def costs(a,D,O,nom,H=30,feature=1,test=1,audit=1,obs=1,trip=1,relcost=1,cap=CAP,hcap=HOURS,discount=.04):
 k,n,b,v=a;lam,dc,mit,mod=[x[:,None,None] for x in D.T];L,ts,tp,enh,fast,stock,on=[x[None,:,None] for x in O.T];auto=np.array([0.,1.])[None,None,:]
 r=np.log10(1e-4/lam);g=-np.log10(1-dc)+np.log10(.7);platform=1+v;pair=comb(n,2)
 # non-recurring design engineering separated from replicating identical channels
 hrel=180*r+170*r*r;hdiag=160*g+150*g*g;hd=420+120*n+40*pair+platform*(hrel+hdiag)+200*mit+220*b+240*v+160*mod+auto*(100+25*n)
 initD=80*(hd+(relcost-1)*platform*hrel+(feature-1)*platform*hdiag)+n*(1800+500*r*r+feature*350*g*g)+900*mit+1200*b+2500*v
 recD=900+250*n+250*platform*r+feature*180*g*g+200*mod+200*v
 years=np.arange(1,H+1);disc=(1+discount)**(-years) if discount else np.ones(H);ann=disc.sum();rate=obs*(.025+.035*(years>10)+.025*(years>25));nu=(rate*disc).sum()/ann*(1+.20*g+.25*v)
 od=nu*(9000+2500*n+5000*g+5000*v+2000*b)*(1-.55*mod)
 ns=n*(12/ts-12/tp);np_=n*(12/tp-1/L);nf=n/L;tests=ns+np_+nf
 testing=test*(ns*(160+90*enh)+np_*(500+180*enh)+nf*(1000+400*enh));ev=nom[:,:,MI['maintenance_events']][:,:,None];st=nom[:,:,MI['str']][:,:,None];off=nom[:,:,MI['offline_hours']][:,:,None]
 ho=ns*(1+enh*.4)+np_*(3+enh)+nf*(6+enh*2)+ev*(3+2*fast)+10*n+10*stock+10*fast+auto*.10*tests
 upkeep=1000+380*n+850*fast+450*stock+200*on+80*n*auto;repair=ev*(350+120*fast);tripcost=trip*(250000*st+2000*off);oo=nu*(5000+2500*n+3500*g)*(1-.55*stock)*(1-.20*mod)
 # Qualification: same mandatory scope for both workflows, different setup/recurring workload.
 hqe=250+95*n+35*pair+platform*(100*r+130*r*r+130*g+170*g*g)+200*mit+260*b+240*v+70*mod+40*on
 hq=hqe*(1-.28*auto)+auto*(300+35*n);review=(22+8*n+.5*ns+1.7*np_+4*nf+3*ev+10*on)*(1-.45*auto)+12*auto
 oq=nu*(7000+3500*n+6500*g+6500*v+3000*b)*(1-.5*mod)*(1-.30*auto)
 jd=initD/ann+recD+od+np.zeros_like(hq+ho);jo=testing+upkeep+repair+tripcost+oo+np.zeros_like(hq);jq=audit*(100*hq/ann+100*review+oq+450*auto)+np.zeros_like(jo)
 vals=np.stack([jd,jo,jq],-1);W=vals.sum(-1);shape=W.shape
 hrs=np.stack([np.broadcast_to(x,shape) for x in (hd,ho,hq)],-1);B=np.maximum(vals/np.asarray(cap),hrs/np.asarray(hcap));B[...,2]=np.maximum(B[...,2],review/QH_CAP)
 adm=(B<=1+1e-12).all(-1)&((on==0)|(n>k))
 return dict(vals=vals,W=W,B=B,peak=B.max(-1),spread=B.max(-1)-B.min(-1),bsum=B.sum(-1),adm=adm,hrs=hrs,review=np.broadcast_to(review,shape),obs=np.stack([np.broadcast_to(z,shape) for z in (od,oo,audit*oq)],-1),test=np.broadcast_to(testing,shape),trip=np.broadcast_to(tripcost,shape),repair=np.broadcast_to(repair,shape),ann=ann)

def base_gate(a,sc,c,O,g):
 k,n,b,v=a;on=O[:,6].astype(bool)[None,:,None];ad=(n-k>=g['fault'])
 if g['online_required']:ad=ad&on&(n-k-1>=g['fault'])
 m=lambda q:sc[:,:,SM[q]][:,:,None]
 return c['adm']&ad&(m('mission_lb')>=g['mission'])&(m('availability')>=g['avail'])&(m('str')<=g['strmax'])&(m('channel_R1y')>=g['chR'])&(m('restoration24')>=g['rest'])

def pick(f,c,kind='cost'):
 if not f.any():return None
 keys=['peak','bsum','W'] if kind=='peak' else ['W','peak','bsum']
 ix=np.flatnonzero(f.ravel())
 for key in keys:
  if len(ix)==1:break
  z=c[key].ravel()[ix];ix=ix[z==z.min()]
 return np.unravel_index(ix[0],f.shape)

def eq(f,c,kind='burden'):
 # Lexicographic best response: burden first, then own monetary cost (cost-only optional).
 gs=[];improvements=[]
 for i in range(3):
  own=c['B'][...,i] if kind=='burden' else c['vals'][...,i];cost=c['vals'][...,i];best=np.min(np.where(f,own,np.inf),axis=i,keepdims=True);match=f&(own<=best+1e-12);bestcost=np.min(np.where(match,cost,np.inf),axis=i,keepdims=True);gs.append(match&(cost<=bestcost+1e-7));improvements.append(np.where(f,np.maximum(0,own-best),np.inf))
 return f&np.logical_and.reduce(gs),improvements

def pareto3(B):
 """Exact weak Pareto set for 3 burden dimensions, retaining one identical vector.
 Sweep in lexicographic order; Fenwick prefix-minimum of third coordinate on second.
 """
 if len(B)==0:return np.zeros(0,dtype=int)
 order=np.lexsort((B[:,2],B[:,1],B[:,0]));rank=np.searchsorted(np.unique(B[:,1]),B[:,1])+1;tree=np.full(rank.max()+1,np.inf);keep=[]
 for i in order:
  j=rank[i];z=np.inf
  while j>0:z=min(z,tree[j]);j-=j&-j
  if z<=B[i,2]:continue
  keep.append(i);j=rank[i]
  while j<len(tree):tree[j]=min(tree[j],B[i,2]);j+=j&-j
 return np.array(keep,dtype=int)

def global_pick(fs,cs,kind='cost'):
 res=[(a,pick(f,cs[a],kind)) for a,f in fs.items()];res=[(a,i) for a,i in res if i is not None]
 if not res:return None
 if kind=='cost':return min(res,key=lambda z:(cs[z[0]]['W'][z[1]],cs[z[0]]['peak'][z[1]],cs[z[0]]['bsum'][z[1]]))
 return min(res,key=lambda z:(cs[z[0]]['peak'][z[1]],cs[z[0]]['bsum'][z[1]],cs[z[0]]['W'][z[1]]))

def frontier(fs,cs):
 B=[];W=[];ids=[];ars=[];aa=list(fs)
 for i,a in enumerate(aa):
  ix=np.flatnonzero(fs[a].ravel());B.append(cs[a]['B'].reshape(-1,3)[ix]);W.append(cs[a]['W'].ravel()[ix]);ids.append(ix);ars.append(np.full(len(ix),i,int))
 if not sum(map(len,ids)):return []
 B=np.concatenate(B);W=np.concatenate(W);ids=np.concatenate(ids);ars=np.concatenate(ars)
 # Sort by W first to keep cheapest representative when burden coordinates identical.
 order=np.argsort(W,kind='stable');p=order[pareto3(B[order])];return [(aa[ars[j]],np.unravel_index(ids[j],fs[aa[ars[j]]].shape)) for j in p]

def balance(fs,cs,eps,spread,needfront=False):
 least=global_pick(fs,cs,'cost')
 if least is None:return None,None,[]
 w0=cs[least[0]]['W'][least[1]];limited={a:f&(cs[a]['W']<=w0*(1+eps)+1e-7) for a,f in fs.items()};mm=global_pick(limited,cs,'peak');fr=[]
 if needfront or cs[mm[0]]['spread'][mm[1]]>spread+1e-12:
  fr=frontier(limited,cs);valid=[(a,i) for a,i in fr if cs[a]['spread'][i]<=spread+1e-12]
  if not valid:return least,None,fr
  mm=min(valid,key=lambda z:(cs[z[0]]['peak'][z[1]],cs[z[0]]['bsum'][z[1]],cs[z[0]]['W'][z[1]]))
 return least,mm,fr

def record(a,i,D,O,nom,sc,c):
 d,o,q=i;lam,dc,mit,mod=D[d];L,ts,tp,enh,fast,stock,on=O[o];v=c['vals'][i];B=c['B'][i];hours=c['hrs'][i];obs=c['obs'][i];n=nom[a][d,o];s=sc[a][d,o]
 row=dict(architecture=name(a),k=a[0],N=a[1],modified=a[2],diverse=a[3],D_id=d,O_id=o,Q_id=q,lambda_class=lam,DC=dc,CCF_control=int(mit),modularity=int(mod),surveillance_months=ts,partial_PTI_months=tp,full_PTI_years=L,enhanced_test=int(enh),fast_repair=int(fast),stock=int(stock),online_test=int(on),qualification_workflow=['manual','automated'][q],D_cost=v[0],OM_cost=v[1],Q_cost=v[2],total=c['W'][i],NPV=c['W'][i]*c['ann'],D_burden=B[0],OM_burden=B[1],Q_burden=B[2],peak=c['peak'][i],spread=c['spread'][i],D_initial_hours=hours[0],OM_annual_hours=hours[1],Q_initial_hours=hours[2],Q_review_hours=c['review'][i],D_obs=obs[0],OM_obs=obs[1],Q_obs=obs[2],test_cost=c['test'][i],trip_outage_cost=c['trip'][i],repair_cost=c['repair'][i])
 row.update({'nom_'+m:float(n[j]) for j,m in enumerate(MET)});row.update({m:float(s[j]) for j,m in enumerate(SCREEN)});return row

def solve_set(D,O,nom,sc,cs,g,details=False,targets=TARGETS):
 base={a:base_gate(a,sc[a],cs[a],O,g) for a in ARCH};rr=[];cand=[];game=[];barg=[];pareto=[];fair=[];coal=[]
 for p in targets:
  fs={a:base[a]&(sc[a][:,:,SM['pfd']][:,:,None]<=p*(1-g['reserve'])) for a in ARCH};least,bal,front=balance(fs,cs,g['epsilon'],g['spread'],details)
  def row(z,typ,**extra):
   return dict(target=p,criterion=typ,**extra,**(record(z[0],z[1],D,O,nom,sc,cs[z[0]]) if z else {'architecture':'none'}))
  mm=global_pick(fs,cs,'peak');limited={a:f&(cs[a]['W']<=cs[least[0]]['W'][least[1]]*(1+g['epsilon'])+1e-7) for a,f in fs.items()} if least else fs;capmin=global_pick(limited,cs,'peak');rr.extend([row(least,'least_cost'),row(bal,'balanced'),row(capmin,'minimax_10pct'),row(mm,'minimax_unrestricted')]);
  if not details:continue
  w0=cs[least[0]]['W'][least[1]] if least else np.inf
  for a,i in front:pareto.append(row((a,i),'burden_pareto',cost_premium=cs[a]['W'][i]/w0-1))
  for ep in [0,.025,.05,.10,.15,.20,.30,.50,1.]:
   _,z,_=balance(fs,cs,ep,g['spread']);_,zm,_=balance(fs,cs,ep,1.);fair.append(row(z,'fairness',epsilon=ep,W0=w0));fair.append(row(zm,'minimax_frontier',epsilon=ep,W0=w0))
  refs={};eqrows=[]
  for a,f in fs.items():
   c=cs[a];pmin=float(np.min(sc[a][:,:,SM['pfd']]));physical=(sc[a][:,:,SM['pfd']]<=p*(1-g['reserve']))
   ar=dict(target=p,architecture=name(a),min_PFD=pmin,pfd_pairs=int(physical.sum()),RAMS_pairs=int(np.any(base[a],axis=2).sum()),admitted_profiles=int(f.sum()),min_cost=np.nan,local_peak=np.nan,local_spread=np.nan,global_budget_eligible=False,reason='no_admissible_profile')
   if f.any():
    z0=pick(f,c);fl=f&(c['W']<=1.1*c['W'][z0]+1e-7);z1=pick(fl,c,'peak');zcap=z1;
    # local compromise subject to same spread, using local burden-Pareto frontier if needed
    if c['spread'][z1]>g['spread']:
     fr=frontier({a:fl},cs);vv=[i for aa,i in fr if c['spread'][i]<=g['spread']];z1=min(vv,key=lambda i:(c['peak'][i],c['bsum'][i],c['W'][i])) if vv else None
    ar.update(min_cost=c['W'][z0],reason='feasible',global_budget_eligible=bool(np.any(f&(c['W']<=w0*(1+g['epsilon'])+1e-7))))
    cand.append(dict(**ar,criterion='architecture_minimax_10pct',**{k:v for k,v in record(a,zcap,D,O,nom,sc,c).items() if k!='architecture'}))
    cand.append(dict(**ar,criterion='architecture_least_cost',**{k:v for k,v in record(a,z0,D,O,nom,sc,c).items() if k!='architecture'}))
    if z1 is not None:
     cand.append(dict(**ar,criterion='architecture_balanced',**{k:v for k,v in record(a,z1,D,O,nom,sc,c).items() if k!='architecture'}))
    else:cand.append(dict(**ar,criterion='architecture_balanced_unavailable'))
    en,gg=eq(f,c);ec,_=eq(f,c,'cost');gr=dict(**ar,equilibria=int(en.sum()),cost_equilibria=int(ec.sum()))
    if en.any():
     be=pick(en,c);we=np.unravel_index(np.argmax(np.where(en,c['W'],-np.inf)),f.shape);wp=np.unravel_index(np.argmax(np.where(en,c['peak'],-np.inf)),f.shape);gr.update(best_GNE=c['W'][be],worst_GNE=c['W'][we],worst_peak=c['peak'][wp],PoA=c['W'][we]/c['W'][z0],PoS=c['W'][be]/c['W'][z0]);refs[a]=we;eqrows.append((a,we,wp,be));
    game.append(gr)
   else:
    if a[1]-a[0]<g['fault']:ar['reason']='external_failure_tolerance'
    elif not physical.any():ar['reason']='PFD'
    elif not np.any(base[a]):ar['reason']='RAMS_or_resource'
    else:ar['reason']='joint_RAMs_PFD_resource'
    cand.append(dict(**ar,criterion='architecture_unavailable'));game.append(dict(**ar,equilibria=0,cost_equilibria=0))
  if eqrows:
   a,we,wp,be=min(eqrows,key=lambda z:(cs[z[0]]['peak'][z[2]],cs[z[0]]['W'][z[1]]));rr.append(row((a,wp),'worst_GNE_peak'))
   a,we,wp,be=min(eqrows,key=lambda z:cs[z[0]]['W'][z[1]]);rr.append(row((a,we),'worst_GNE_cost'))
  # A common, target-dependent disagreement profile: conventional 2oo3 adverse GNE, fallback least-cost architecture adverse GNE.
  refa=(2,3,0,0) if (2,3,0,0) in refs else least[0] if least and least[0] in refs else None
  if refa is not None:
   refi=refs[refa];refB=cs[refa]['B'][refi];refW=cs[refa]['W'][refi];best=None
   for a,f in fs.items():
    c=cs[a];gain=refB-c['B'];ok=f&(gain>1e-12).all(-1);prodg=np.where(ok,np.prod(gain,axis=-1),-np.inf)
    if ok.any():
     i=np.unravel_index(np.argmax(prodg),f.shape);value=prodg[i];
     if best is None or value>best[0]:best=(value,a,i)
   z=(best[1],best[2]) if best else None;rr.append(row(z,'bargaining',reference_architecture=name(refa),ref_D=refB[0],ref_OM=refB[1],ref_Q=refB[2],ref_cost=refW))
   barg.append(row(z,'strict_Nash_bargaining',reference_architecture=name(refa),ref_D=refB[0],ref_OM=refB[1],ref_Q=refB[2],ref_cost=refW,Nash_product=best[0] if best else 0))
  else:rr.append(row(None,'bargaining',reference_architecture='none'))
  if bal or capmin:
   a,i=bal or capmin;c=cs[a];f=fs[a];en,gaps=eq(f,c);B=c['B'][i];gain=[]
   for pl in range(3):
    sl=list(i);sl[pl]=slice(None);sl=tuple(sl);ok=f[sl];gain.append(float(max(0,B[pl]-np.min(c['B'][sl][...,pl][ok]))))
   co=[]
   for p1,p2 in [(0,1),(0,2),(1,2)]:
    sl=list(i);sl[p1]=slice(None);sl[p2]=slice(None);sl=tuple(sl);ok=f[sl];bb=c['B'][sl];g1=B[p1]-bb[...,p1];g2=B[p2]-bb[...,p2];im=ok&(g1>1e-12)&(g2>1e-12);co.append(float(np.max(np.where(im,g1+g2,0))))
   coal.append(dict(target=p,architecture=name(a),is_GNE=int(en[i]),D_gain=gain[0],OM_gain=gain[1],Q_gain=gain[2],DO_joint_gain=co[0],DQ_joint_gain=co[1],OQ_joint_gain=co[2]))
 return rr,cand,game,barg,pareto,fair,coal

def run(ref=False):
 D,O,nom,sc=load(ref);cs={a:costs(a,D,O,nom[a]) for a in ARCH};tag='_refined' if ref else ''
 r,c,g,b,p,f,co=solve_set(D,O,nom,sc['robust'],cs,REF,True)
 for nm,x in [('principal',r),('candidates',c),('game',g),('bargaining',b),('pareto',p),('fairness',f),('deviations',co)]:write(nm+tag,x)
 print('reference',[(x['target'],x['criterion'],x['architecture'],round(x.get('peak',0),3)) for x in r],flush=True)
 if ref:return
 gates=[]
 cases={'PFD_only':PFD_ONLY,'RAMS_unrestricted':dict(REF,fault=0),'RAMS_single_fault':REF,'RAMS_two_faults':dict(REF,fault=2),'online_plus_one':dict(REF,online_required=True),'strict_availability':dict(REF,avail=.9999,mission=.995,strmax=.005),'strict_channel_R':dict(REF,chR=.95),'fast_restoration':dict(REF,rest=.9),'no_skew_5pp':dict(REF,spread=.05),'no_skew_10pp':dict(REF,spread=.10),'no_skew_20pp':dict(REF,spread=.20),'no_spread_limit':dict(REF,spread=1.),'reserve_0':dict(REF,reserve=0),'reserve_25':dict(REF,reserve=.25),'reserve_50':dict(REF,reserve=.50)}
 for label,ga in cases.items():
  rr,*_=solve_set(D,O,nom,sc['robust'],cs,ga);gates.extend(dict(case=label,**x) for x in rr)
 for group in ['nominal','low_CCF','high_CCF']:
  rr,*_=solve_set(D,O,nom,sc[group],cs,REF);gates.extend(dict(case=group,**x) for x in rr)
 write('gate_sensitivity',gates);print('gates complete',flush=True)
 # Master target envelope: each architecture separately; no cost premium for individual envelope.
 env=[];base={a:base_gate(a,sc['robust'][a],cs[a],O,REF) for a in ARCH}
 for p0 in np.geomspace(1e-2,1e-6,81):
  fs={a:base[a]&(sc['robust'][a][:,:,SM['pfd']][:,:,None]<=p0*(1-REF['reserve'])) for a in ARCH};least,bal,_=balance(fs,cs,REF['epsilon'],REF['spread'])
  for a,f0 in fs.items():
   i0=pick(f0,cs[a]);ip=pick(f0,cs[a],'peak');env.append(dict(target=p0,architecture=name(a),cost=cs[a]['W'][i0] if i0 else np.nan,peak=cs[a]['peak'][ip] if ip else np.nan,selected=int(bal is not None and bal[0]==a),selected_peak=cs[a]['peak'][bal[1]] if bal is not None and bal[0]==a else np.nan))
 write('master_envelope',env);print('envelope complete',flush=True)
 econ=[]
 for t,d,q in product([.25,1,4,16,64],[.5,1,2,4],[.5,1,2]):
  cc={a:costs(a,D,O,nom[a],test=t,feature=d,audit=q) for a in ARCH};rr,*_=solve_set(D,O,nom,sc['robust'],cc,REF);econ.extend(dict(test_multiplier=t,feature_multiplier=d,audit_multiplier=q,**x) for x in rr if x['criterion'] in ['balanced','least_cost','minimax_10pct']);del cc
 write('economic_map',econ);print('economic complete',flush=True)
 life=[]
 for h,o in product([10,20,30,40],[0,.5,1,2]):
  cc={a:costs(a,D,O,nom[a],H=h,obs=o) for a in ARCH};rr,*_=solve_set(D,O,nom,sc['robust'],cc,REF);life.extend(dict(H=h,obs_multiplier=o,**x) for x in rr if x['criterion'] in ['balanced','minimax_10pct']);del cc
 write('lifecycle',life)
 sens=[]
 for t,r0 in product([.1,1,10],[.25,1,4]):
  cc={a:costs(a,D,O,nom[a],trip=t,relcost=r0) for a in ARCH};rr,*_=solve_set(D,O,nom,sc['robust'],cc,REF);sens.extend(dict(trip_multiplier=t,reliability_cost_multiplier=r0,**x) for x in rr if x['criterion'] in ['balanced','minimax_10pct']);del cc
 write('reliability_trip_sensitivity',sens)
 capres=[]
 for j,v in product(range(3),[.5,.75,1.25,2]):
  cap=CAP.copy();hcap=HOURS.copy();cap[j]*=v;hcap[j]*=v;cc={a:costs(a,D,O,nom[a],cap=cap,hcap=hcap) for a in ARCH};rr,*_=solve_set(D,O,nom,sc['robust'],cc,REF);capres.extend(dict(player=['D','OM','Q'][j],capacity_multiplier=v,**x) for x in rr if x['criterion'] in ['balanced','minimax_10pct']);del cc
 write('capacity',capres)
 # Diagnostic substitution: conditional on architecture & fixed DC, reoptimise all other actions.
 diag=[]
 for p0 in TARGETS:
  for a in [x for x in ARCH if name(x) in ['1oo2','2oo3','2oo4','2oo4-M','1oo2-D','2oo4-M-D']]:
   c=cs[a];ff=base[a]&(sc['robust'][a][:,:,SM['pfd']][:,:,None]<=p0*(1-REF['reserve']))
   for dc in np.unique(D[:,1]):
    f0=ff&(D[:,1,None,None]==dc);i=pick(f0,c);diag.append(dict(target=p0,DC_fixed=dc,**(record(a,i,D,O,nom,sc['robust'],c) if i else {'architecture':name(a)})))
 write('diagnostic_tradeoff',diag)
 summary=dict(architectures=len(ARCH),design_actions=len(D),operations_actions=len(O),qualification_actions=2,profiles=len(ARCH)*len(D)*len(O)*2,scenarios=len(SC),targets=len(TARGETS),economics=len(econ)//3,gate_scenarios=len(cases)+3,game_feasible=sum(x['admitted_profiles']>0 for x in g),game_GNE=sum(x['equilibria']>0 for x in g),max_PoA=max([x.get('PoA',0) for x in g]),balanced_success=sum(x['criterion']=='balanced' and x['architecture']!='none' for x in r));(OUT/'summary.json').write_text(json.dumps(summary,indent=2));print(summary,flush=True)
if __name__=='__main__':run('--refine' in sys.argv)
