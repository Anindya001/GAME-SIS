"""R6: finite-menu low-demand dependability screening. Rates per hour; times hours.
Independent channel CTMC exact transient, nested periodic tests; common all-channel
shock screening, short test windows via separate exposure screen. See MODEL.md.
"""
from itertools import product
from math import comb, factorial
from functools import lru_cache
import numpy as np
from scipy.linalg import expm
from numpy.polynomial.legendre import leggauss
Y=8760.; TARGETS=np.array([1e-2,1e-3,1e-4,1e-5,1e-6]); RESERVE=.1
CAP=np.array([35000.,40000.,30000.]); HOURS=np.array([6000.,1200.,4000.]); QH_CAP=600.
# Architecture tuple k,N,modified-first-detected-bypass,diverse-equivalent
ARCH=[(k,n,0,0) for n in range(1,5) for k in range(1,n+1)]+[(2,4,1,0),(1,2,0,1),(1,3,0,1),(2,3,0,1),(2,4,0,1),(2,4,1,1)]
def name(a):
 k,n,b,v=a;return f'{k}oo{n}'+('-M' if b else '')+('-D' if v else '')
def menus(ref=False):
 # Reliability classes express achievable intrinsic rate before diagnostic overhead.
 rates=[1e-7,3e-7,1e-6,3e-6,1e-5,3e-5,1e-4] if not ref else [1e-7,2e-7,3e-7,6e-7,1e-6,2e-6,3e-6,6e-6,1e-5,2e-5,3e-5,6e-5,1e-4]
 dc=[.3,.6,.8,.9,.95,.99] if not ref else [.3,.45,.6,.7,.8,.85,.9,.925,.95,.975,.99]
 D=np.array(list(product(rates,dc,[0,1],[0,1])),float) # rate, DC, CCF control, modularity
 sched=[(l,s,p) for l in [1,2,5] for p in [3,6,12] for s in [1,3,6,12] if p%s==0]
 O=np.array([(*sp,e,f,st,on) for sp in sched for e,f,st,on in product([0,1],repeat=4)],float)
 return D,O
# scenario tuple rate multiplier, CCF multiplier, adverse service, safe-rate multiplier
# service couples lower test coverage and slower repair; safe-rate split varies with rate corner.
SC=[('nominal',1.,1.,0,1.)]+[(f'r{r}_b{b}_s{s}',r,b,s,1.25 if r>1 else .8) for r,b,s in product([.8,1.25],[.5,2.],[0,1])]
MET=['pfd','pfd_ind','pfd_ccf','pfd_test','pfd_voter','spur_occ','str','str_ind','str_common','str_test','outage','availability','mission_lb','maintenance_events','degraded','mttr','restoration24','lambda_S','lambda_D','lambda_DU','lambda_DD','beta','dc_common','q_s','q_p','channel_mttf_y','channel_R1y','test_hours','offline_hours','voter_str','online_exposure']
MI={m:i for i,m in enumerate(MET)}

def params(D, O, family, sc):
 _,rf,bf,service,sf=sc
 lam,dc,mit,mod=D.T;L,ts,tp,enh,fast,stock,on=O
 # safe & dangerous per-channel base equal at nominal, diagnostic added hardware overhead
 ld=lam*rf*(1+.10*((dc-.3)/.69)**2); ls=lam*rf*sf*(1+.08*((dc-.3)/.69)**2)
 beta=np.zeros_like(ld) if family==0 else np.minimum(.2,np.where(mit>0,.003,.02)*bf*(.20 if family==2 else 1.))
 dc_c=.5*dc; bs=.2*beta
 S=(1-bs)*ls; DD=(1-beta)*ld*dc; U=(1-beta)*ld*(1-dc)
 CU=beta*ld*(1-dc_c); CR=bs*ls+beta*ld*dc_c
 # false diagnostic alarms separate from intrinsic hardware reliability
 alarm=(.0003+.002*((dc-.3)/.69)**2)/Y*rf
 R=S+DD+alarm
 tau=(4 if fast else 24)*(1.5 if service else 1.)*(.8 if stock else 1.)
 qs=(.65 if enh else .45)-(.05 if service else 0);qp=(.985 if enh else .95)-(.02 if service else 0)
 return ld,ls,beta,dc_c,R,U,CU,CR,tau,qs,qp,alarm

def HR_coeff(R,U,mu):
 # solve H' = -(R+U)H+mu Rstate, Rstate'=R H-mu Rstate
 a=R+U+mu;disc=np.sqrt(np.maximum(a*a-4*mu*U,0));slow=-2*mu*U/(a+disc);fast=-(a+disc)/2
 return slow,fast,disc

def transient(h,r,rateR,rateU,mu,t):
 """broadcast last dimension time; initial h,r vectors; stable eigenvalue form."""
 slow,fast,disc=HR_coeff(rateR,rateU,mu)
 dh=-(rateR+rateU)*h+mu*r;dr=rateR*h-mu*r
 ah=(dh-fast*h)/disc;ar=(dr-fast*r)/disc
 es=np.exp(slow[...,None]*t);ef=np.exp(fast[...,None]*t)
 H=ah[...,None]*es+(h-ah)[...,None]*ef
 R=ar[...,None]*es+(r-ar)[...,None]*ef
 return np.clip(H,0,1),np.clip(R,0,1)

@lru_cache(None)
def lattice(n):
 return [(h,r,n-h-r,factorial(n)/(factorial(h)*factorial(r)*factorial(n-h-r))) for h in range(n+1) for r in range(n-h+1)]
def fatal(k,n,b,h,r,u): return h+r-(1 if b and r>0 else 0)<k
def spur(k,b,r):return r>=k+b

def metrics_ind(a,H,R,U,weights,rateR,rateU):
 k,n,b,v=a;avg=lambda x: np.sum(x*weights,axis=(-1,-2))
 pfd=np.zeros(H.shape[0]);occ=pfd.copy();cross=pfd.copy();deg=pfd.copy();events=pfd.copy()
 for h,r,u,c in lattice(n):
  prob=c*H**h*R**r*U**u;z=avg(prob)
  if fatal(k,n,b,h,r,u):pfd+=z
  if spur(k,b,r):occ+=z
  if r+u>0:deg+=z
  if r==k+b-1:cross+=z*h*rateR*Y
  events+=z*h*(rateR+rateU)*Y
 return pfd,occ,cross,deg,events

def physics_group(D,O,archs,sc,order=10):
 """One scenario, one common-cause family; output [D,O,metric].
 Normal-operation independent channels are exact up to time quadrature; scheduled tests
 represented as instantaneous restorations plus finite-duration conservative screening additions.
 """
 family=0 if archs[0][1]==1 else (2 if archs[0][3] else 1)
 # Only parameters affecting physics; modularity has no direct credit. Test mode is postprocessed.
 Du,di=np.unique(D[:,:3],axis=0,return_inverse=True);Du=np.column_stack((Du,np.zeros(len(Du))))
 Ou,oi=np.unique(O[:,:6],axis=0,return_inverse=True);out={a:np.zeros((len(Du),len(Ou),2,len(MET))) for a in archs}
 x,w=leggauss(order)
 for j,o in enumerate(Ou):
  L,ts,tp,enh,fast,stock=o;full=L*Y;T=ts*Y/12;m=int(round(full/T));mp=int(round(tp/ts))
  ld,ls,beta,dc_c,rr,uu,cu,cr,tau,qs,qp,alarm=params(Du,(*o,0),family,sc);mu=np.full(len(Du),1/tau)
  # split near the repair transient, then integrate the long interval separately
  split=min(T,20*tau);tt=np.r_[(x+1)*split/2,split+(x+1)*(T-split)/2];ww=np.r_[w*split/2,w*(T-split)/2]/(T*m)
  H=[];R=[];h=np.ones(len(Du));r=np.zeros(len(Du));us=np.zeros_like(h);up=us.copy();uf=us.copy();cc=[]
  for ell in range(m):
   ht,rt=transient(h,r,rr,uu,mu,np.r_[tt,T]);H.append(ht[:,:-1]);R.append(rt[:,:-1]);hn,rn=ht[:,-1],rt[:,-1];new=np.maximum(0,h+r-hn-rn)
   us+=qs*new;up+=(qp-qs)*new;uf+=(1-qp)*new
   # Nested surveillance and partial-test coverage for common-mode latent failures (reduced credit).
   qcs=.5*qs;qcp=.8*qp
   age=tt+(qcp-qcs)*(ell%mp)*T+(1-qcp)*ell*T
   cc.append(-np.expm1(-cu[:,None]*age[None,:]));h=hn+us;us[:]=0;r=rn
   if (ell+1)%mp==0:h+=up;up[:]=0
  H=np.stack(H,axis=1);R=np.stack(R,axis=1);U=np.maximum(0,1-H-R);CC=np.stack(cc,axis=1)
  weights=ww[None,None,:];pcc=np.sum(CC*weights,axis=(1,2));rmax=np.max(R,axis=(1,2));umax=np.max(U,axis=(1,2));# pointwise conservative channel latent bound includes unseen inter-node variation by max inter-node gap
  # exact worst-independent latent marginal bounded by last sample + rate * largest node gap
  dtgap=np.max(np.diff(np.r_[0,tt,T]));umax=np.minimum(1,umax+uu*dtgap);rmax=np.minimum(1,rmax+rr*dtgap)
  # stronger universal R-state upper bound: dR/dt<=rr-mu R, initial zero; avoids loose node-gap overestimate
  rmax=np.minimum(rmax,rr/mu)
  ccf_detect=np.minimum(1,beta*ld*dc_c*tau) # conservative DD availability allowance, not fail-trip state identity
  voter= (5e-8 if sc[0]=='nominal' else 1e-7);voter_str=.001 if sc[0]=='nominal' else .002
  ns=12/ts-12/tp;np_=12/tp-1/L;nf=1/L
  durS=.25+.15*enh;durP=1+.5*enh;durF=2.+enh
  for a in archs:
   k,n,b,v=a;p,occ,cross,deg,events=metrics_ind(a,H,R,U,weights,rr,uu)
   tests=n*(ns+np_+nf);testhours=n*(ns*durS+np_*durP+nf*durF)
   # Common shock safe/detected events assumed capable of tripping all configurations.
   cstr=cr*Y;rep=events+n*(cu+cr)*Y
   # fixed recovery time after a trip, screening approximation, not exact plant Markov process
   for on in [0,1]:
    if on and n<=k:continue
    if on:
     ub=np.minimum(1,umax+uu*durF);rb=np.minimum(1,rmax+rr*durF)
     # one test bypass; no second bypass credited, static k of n-1 applies
     pby=sum(comb(n-1,i)*ub**i*(1-ub)**(n-1-i) for i in range(n-k,n))
     sby=sum(comb(n-1,i)*rb**i*(1-rb)**(n-1-i) for i in range(k,n))
     test_str=tests*sby+(testhours/Y)*(n-1)*rr*Y*np.minimum(1,sum(comb(n-2,i)*rb**i*(1-rb)**(n-2-i) for i in range(max(0,k-1),n-1)))+tests*2e-6
     test_pfd=testhours/Y*pby;off=0.;online_exp=testhours/Y
    else:test_str=np.full_like(p,tests*2e-6);test_pfd=np.zeros_like(p);off=testhours;online_exp=0.
    str_=cross+cstr+test_str+voter_str;outage=off+48*str_ # sum-of-exposure annual outage estimate
    # first-passage lower bound in the no-test-window benchmark plus test-event allowance
    mission=np.maximum(0,1-occ-str_)
    pfd=np.minimum(1,p+pcc+ccf_detect+test_pfd+voter)
    data=[pfd,p,pcc+ccf_detect,test_pfd,voter,occ,str_,cross,cstr,test_str,outage,np.maximum(0,1-outage/Y),mission,rep,deg,tau,1-np.exp(-24/tau),ls,ld,ld*(1-Du[:,1]),ld*Du[:,1],beta,dc_c,qs,qp,1/(Y*(ls+ld)),np.exp(-Y*(ls+ld)),testhours,off,voter_str,online_exp]
    out[a][:,j,on,:]=np.column_stack([np.broadcast_to(z,p.shape) for z in data])
 # invalid online entries have pfd = 1; costs gate too
 for a in archs:
  if a[1]<=a[0]:out[a][:,:,1,MI['pfd']]=1.;out[a][:,:,1,MI['availability']]=0.;out[a][:,:,1,MI['mission_lb']]=0.
 return {a:z[di[:,None],oi[None,:],O[:,6].astype(int)[None,:],:] for a,z in out.items()}

def benchmark_ctmc(a,ls,ld,dc,T,mttr=24,parallel=False):
 """Exact historical single-repair-server 3-count CTMC, perfect proof reset."""
 k,n,b,v=a;states=[(h,r,u) for h,r,u,_ in lattice(n)];idx={s:i for i,s in enumerate(states)};Q=np.zeros((len(states),len(states)));rr=ls+dc*ld;uu=(1-dc)*ld
 for i,(h,r,u) in enumerate(states):
  if h:Q[i,idx[h-1,r+1,u]]=h*rr;Q[i,idx[h-1,r,u+1]]=h*uu
  if r:Q[i,idx[h+1,r-1,u]]=(r if parallel else 1)/mttr
 Q-=np.diag(Q.sum(1));N=len(states);M=np.zeros((2*N,2*N));M[:N,:N]=Q;M[:N,N:]=np.eye(N);z=expm(M*T)[idx[n,0,0],N:]/T
 D=np.array([fatal(k,n,b,*s) for s in states]);S=np.array([spur(k,b,s[1]) for s in states]);cross=np.where(~S,Q[:,S].sum(1),0)
 return z@D,z@S,z@cross*Y

def first_passage(a,ld,ls,dc,beta,dc_c,tau,qs,qp,alarm,ts,tp,L,mission=Y):
 """Exact independent count-chain no-spurious-trip probability from healthy state,
 with nested test resets and independent all-channel detected shock/voter trip hazard.
 Excludes finite test-window trip events (reported separately in screen).
 """
 k,n,b,v=a;bs=.2*beta;rr=(1-bs)*ls+(1-beta)*ld*dc+alarm;uu=(1-beta)*ld*(1-dc);cr=bs*ls+beta*ld*dc_c
 states=[(h,r,s,p,f) for h in range(n+1) for r in range(n-h+1) for s in range(n-h-r+1) for p in range(n-h-r-s+1) for f in [n-h-r-s-p] if not spur(k,b,r)]
 idx={s:i for i,s in enumerate(states)};N=len(states);Q=np.zeros((N,N));p0=np.zeros(N);p0[idx[n,0,0,0,0]]=1
 for i,(h,r,s,p,f) in enumerate(states):
  tr=[((h-1,r+1,s,p,f),h*rr),((h-1,r,s+1,p,f),h*uu*qs),((h-1,r,s,p+1,f),h*uu*(qp-qs)),((h-1,r,s,p,f+1),h*uu*(1-qp)),((h+1,r-1,s,p,f),r/tau)]
  for dst,rate in tr:
   if rate:
    if dst in idx:Q[i,idx[dst]]+=rate
    Q[i,i]-=rate
  Q[i,i]-=cr+.001/Y
 T=ts*Y/12;mp=int(round(tp/ts));mf=int(round(L*Y/T));E=expm(Q*T);t=0;ell=0
 while t<mission-1e-8:
  dt=min(T,mission-t);p0=p0@(E if dt==T else expm(Q*dt));t+=dt;ell+=1
  if dt==T and t<mission-1e-8:
   new=np.zeros_like(p0)
   for i,(h,r,s,p,f) in enumerate(states):
    dst=(n,0,0,0,0) if ell%mf==0 else (h+s+p,r,0,0,f) if ell%mp==0 else (h+s,r,0,p,f)
    new[idx[dst]]+=p0[i]
   p0=new
 return float(p0.sum())
