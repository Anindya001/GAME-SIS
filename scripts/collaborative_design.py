"""Synthetic Type B channel-block screening; not a SIL compliance claim.
Route 2H is conditional on field evidence; shared logic and systematic capability
must be assessed separately. Reuse the baseline physical and resource models.
"""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
for d in ('decision','dependability','study','hardening'):
    sys.path.insert(0,str(ROOT/'model'/d))
import numpy as np
import pandas as pd
import solve as s
import physical_model as pm
from threshold import build_menu
from compute_physics import SM
from game_checks import backwards
CAP,HOURS=pm.CAP,pm.HOURS
TOL=1e-10

def sff(D,a,mode='nominal'):
    lam,dc,mit,mod=D.T
    z=(dc-.3)/.69
    ld,ls=lam*(1+.10*z*z),lam*(1+.08*z*z)
    # Equal safe and dangerous rates: cancel lambda analytically to avoid
    # rate-dependent roundoff at the inclusive 90% SFF threshold.
    if mode=='no_overhead':return (1.+dc)/2.
    if mode=='ccf_adjusted':dc=dc*(1-.5*np.where(mit>0,.005,.02)*(.4 if a[3] else 1))
    return (ls+dc*ld)/(ls+ld)

def eligible(D,a,sil,route,mode):
    hft=a[1]-a[0]
    if route=='none':return np.ones(len(D),bool)
    if route=='2H':return (D[:,1]>=.6)&(hft>=sil-2)
    table=np.array([[0,1,2],[1,2,3],[2,3,4],[3,4,4]])
    band=np.searchsorted([.6,.9,.99],sff(D,a,mode),side='right')
    return table[band,min(hft,2)]>=sil

def feasible(data,p,sil,route,scale=(1,1,1),mode='nominal',min_surv=3,min_full=1,max_dc=.99,min_rate=0.,min_R=.7,max_trip=.01,min_avail=.999,diversity=True,modified=True):
    D,O,aa,nom,w,c0,_,lc=data
    cap=CAP*np.asarray(scale);hours=HOURS*np.asarray(scale)
    fs={};cs={}
    for a in aa:
        c=dict(c0[a]);floor=c['hrs']/hours
        floor[...,2]=np.maximum(floor[...,2],c['review']/(pm.QH_CAP*scale[2]))
        c['floor']=floor;c['B']=np.maximum(c['vals']/cap,floor)
        c['peak']=c['B'].max(-1);c['bsum']=c['B'].sum(-1);c['spread']=np.ptp(c['B'],axis=-1);c['adm']=c['peak']<=1+TOL
        gate=dict(s.REF,chR=min_R,strmax=max_trip,avail=min_avail)
        fs[a]=s.base_gate(a,w[a],c,O,gate)&(lc[a][:,:,None]<=.001)&(w[a][:,:,SM['pfd'],None]<=.9*p)&(eligible(D,a,sil,route,mode)&(D[:,1]<=max_dc)&(D[:,0]>=min_rate))[:,None,None]&((O[:,1]>=min_surv)&(O[:,0]>=min_full))[None,:,None]&(diversity or not a[3])&(modified or not a[2])
        cs[a]=c
    return fs,cs

def limited(fs,c,w0):return {a:f&(c[a]['W']<=1.1*w0+1e-7) for a,f in fs.items()}

def max_margin(fs,c,w,p):
    choices=[]
    for a,f in fs.items():
        ix=np.where(f)
        if not len(ix[0]):continue
        m=lambda x:w[a][:,:,SM[x]]
        v=np.minimum.reduce([1-m('pfd')/(.9*p),1-m('str')/.01,(m('availability')-.999)/.001,(m('channel_R1y')-.7)/.3])[ix[:2]]
        j=np.lexsort((c[a]['W'][ix],c[a]['peak'][ix],-v))[0]
        choices.append((-v[j],c[a]['peak'][ix][j],c[a]['W'][ix][j],a,tuple(x[j] for x in ix)))
    return min(choices)[-2:] if choices else None

def delegated(fs,c,order):
    choices=[]
    for a,f in fs.items():
        if f.any():
            i=backwards(f,c[a],order);choices.append((c[a]['W'][i],c[a]['peak'][i],a,i))
    return min(choices)[-2:] if choices else None

def adverse(fs,c,ref):
    a,_=ref;en,_=s.eq(fs[a],c[a])
    return (a,np.unravel_index(np.argmax(np.where(en,c[a]['W'],-np.inf)),en.shape)) if en.any() else None

def rec(data,c,z,**extra):
    if z is None:return dict(**extra,architecture='none')
    D,O,_,nom,w,_,_,lc=data;a,i=z
    r=s.record(a,i,D,O,nom,w,c[a]);r.update(extra)
    r.update(hft_channel=a[1]-a[0],sff_nominal=sff(D,a)[i[0]],sff_ccf_adjusted=sff(D,a,'ccf_adjusted')[i[0]],lco_worst=lc[a][i[:2]])
    return r

def agreement(fs,c,ref,cap):
    """Exact water filling; money only, nonnegative net charges, fixed hours."""
    counts=np.zeros(4,int);best=None
    for a,f in fs.items():
        ix=np.where(f)
        if not len(ix[0]):continue
        cc=c[a];B=cc['B'][ix];floor=cc['floor'][ix];W=cc['W'][ix];gain=ref-B
        counts[0]+=np.all(gain>TOL,axis=1).sum();counts[1]+=(np.all(gain>=-TOL,axis=1)&np.any(gain>TOL,axis=1)).sum()
        head=ref-floor;slack=ref@cap-W
        strict=(head>TOL).all(1)&(slack>TOL);weak=(head>=-TOL).all(1)&(head>TOL).any(1)&(slack>TOL)
        counts[2]+=strict.sum();counts[3]+=weak.sum()
        if not strict.any():continue
        h=np.maximum(head,0)*cap;avail=np.minimum(np.maximum(slack,0),h.sum(1));x,y,z=np.sort(h,axis=1).T
        t=np.where(avail<=3*x,avail/3,np.where(avail<=x+2*y,(avail-x)/2,avail-x-y));g=np.minimum(h,t[:,None])/cap
        prod=np.where(strict,np.prod(g,axis=1),-np.inf);j=int(np.argmax(prod));i=tuple(v[j] for v in ix)
        if best is None or prod[j]>best[0]:
            net=cap*(ref-g[j]);net*=W[j]/net.sum();post=np.maximum(net/cap,floor[j])
            assert np.all(post<ref-TOL) and np.isclose(net.sum(),W[j]) and np.isclose(np.prod(ref-post),prod[j],rtol=1e-8)
            best=(float(prod[j]),a,i,net,post)
    return counts,best

def study():
    rows=[];agreements=[];maps=[];scenarios=[];counts=[]
    specs=[('reference',{})]
    for i,name in enumerate(('development','operations','qualification')):
        for v in (.5,.75,1.25,1.5):
            scale=np.ones(3);scale[i]=v;specs.append((f'{name}_{v:g}',{'scale':tuple(scale)}))
    specs += [('surveillance_6m',{'min_surv':6}),('surveillance_12m',{'min_surv':12}),('full_2y',{'min_full':2}),('full_5y',{'min_full':5}),('dc_80',{'max_dc':.8}),('dc_95',{'max_dc':.95}),('rate_floor_1e-6',{'min_rate':1e-6}),('channel_R_90',{'min_R':.9}),('trip_0.003',{'max_trip':.003}),('availability_0.99999',{'min_avail':.99999}),('no_diversity',{'diversity':False}),('static_only',{'modified':False}),('sff_no_overhead',{'mode':'no_overhead'}),('sff_ccf_adjusted',{'mode':'ccf_adjusted'})]
    for extended in (False,True):
        data=build_menu(return_lco=True,extended=extended);D,O,aa,nom,w,c0,g,lc=data;menu='extended' if extended else 'reference'
        print(menu,len(D)*len(O)*len(aa)*2,flush=True)
        for sil,p in ((3,1e-4),(4,1e-5)):
            for route in ('none','1H','2H'):
                fs,c=feasible(data,p,sil,route);z=s.global_pick(fs,c);n=sum(f.sum() for f in fs.values());counts.append(dict(menu=menu,sil=sil,target=p,route=route,admitted=n))
                if z is not None:
                    w0=c[z[0]]['W'][z[1]];lim=limited(fs,c,w0);dd=delegated(fs,c,(0,1,2));oo=delegated(fs,c,(1,0,2))
                    for rule,zz in [('least_cost',z),('minimax',s.global_pick(lim,c,'peak')),('max_min_margin',max_margin(lim,c,w,p)),('design_first',dd),('operations_first',oo)]:
                        rows.append(rec(data,c,zz,menu=menu,sil=sil,target=p,route=route,rule=rule,W0=w0,admitted=n))
                    for a,f in fs.items():
                        if f.any():rows.append(rec(data,c,(a,s.pick(f,c[a])),menu=menu,sil=sil,target=p,route=route,rule='architecture_least_cost',W0=w0,admitted=n))
                    for label,rr in [('design_first',dd),('operations_first',oo),('adverse_GNE',adverse(fs,c,z))]:
                        if rr is None:continue
                        ref=c[rr[0]]['B'][rr[1]]
                        for captype,fset in [('unrestricted',fs),('owner_10pct',lim)]:
                            cnt,best=agreement(fset,c,ref,CAP);extra=dict(menu=menu,sil=sil,target=p,route=route,disagreement=label,captype=captype,strict_no_transfer=cnt[0],weak_no_transfer=cnt[1],strict_transfer=cnt[2],weak_transfer=cnt[3],ref_arch=pm.name(rr[0]),ref_D=ref[0],ref_O=ref[1],ref_Q=ref[2],W0=w0)
                            if best is None:agreements.append(rec(data,c,None,**extra));continue
                            value,a,i,net,post=best;tr=net-c[a]['vals'][i]
                            agreements.append(rec(data,c,(a,i),**extra,nash=value,net_D=net[0],net_O=net[1],net_Q=net[2],transfer_D=tr[0],transfer_O=tr[1],transfer_Q=tr[2],post_D=post[0],post_O=post[1],post_Q=post[2]))
                if route=='none':continue
                for name,kw in specs:
                    ff,cc=feasible(data,p,sil,route,**kw);zz=s.global_pick(ff,cc)
                    scenarios.append(rec(data,cc,zz,menu=menu,sil=sil,target=p,route=route,scenario=name,admitted=sum(f.sum() for f in ff.values())))
            for route in ('1H','2H'):
                for pp in np.geomspace(1e-3,1e-5,41):
                    ff,cc=feasible(data,pp,sil,route);zz=s.global_pick(ff,cc);extra=dict(menu=menu,sil=sil,target=pp,route=route,admitted=sum(f.sum() for f in ff.values()))
                    maps.append(rec(data,cc,zz,**extra,rule='least_cost'))
                    if zz:
                        lm=limited(ff,cc,cc[zz[0]]['W'][zz[1]])
                        maps.append(rec(data,cc,s.global_pick(lm,cc,'peak'),**extra,rule='minimax',pareto_size=len(s.frontier(lm,cc))))
        if not extended:
            check=pd.DataFrame(counts);assert list(check[check.route=='none'].admitted)==[11028,148]
            r=pd.DataFrame(rows);q=r[(r.route=='none')&(r.rule=='least_cost')];assert np.allclose(q.total,[36299.30444614565,59989.33175869108])
        for name,rr in [('counts',counts),('policies',rows),('agreements',agreements),('map',maps),('scenarios',scenarios)]:pd.DataFrame(rr).to_csv(ROOT/'data'/f'collab_{name}.csv',index=False)
        print(menu,'done',flush=True)
    print('Reference counts and least costs reproduced; agreement invariants checked.',flush=True)

if __name__=='__main__':study()
