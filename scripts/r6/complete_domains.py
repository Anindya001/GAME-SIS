"""Classify the extended reference engineering envelope at one SIL.

No additive PFD exclusion. Existing R5 cache is reused after eliminating
duplicate modularity keys. Every rejection has at least one failing coupled
scenario; every acceptance has all 18 values. No assumptions about an
additive-to-coupled ratio. Results from partial runs are never called complete.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import pickle
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "r5"))
import engine as E


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sil", type=int, choices=[3, 4], required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    sil = args.sil
    p = {3: 1e-4, 4: 1e-5}[sil]
    thr = .9*p
    out = ROOT / "results" / "r6" / f"sil{sil}"
    out.mkdir(parents=True, exist_ok=True)
    menus = E.build()
    D, O = menus["quadratic"][:2]
    assert len(D) % 2 == 0 and np.array_equal(D[::2,:3], D[1::2,:3])
    assert np.all(D[::2,3] == 0) and np.all(D[1::2,3] == 1)
    def key(a, i):
        return (a, int(i[0])//2*2, int(i[1]))
    path = out / "coupled_cache.pkl"
    if not path.exists():
        old = pickle.load(open(ROOT/"results"/"r5"/"coupled_cache.pkl", "rb"))
        merged = {}
        for (a,d,o), vals in old.items():
            dst = merged.setdefault((a,int(d)//2*2,int(o)), {})
            for k,v in vals.items():
                if k in dst:
                    assert abs(dst[k]-v) < 1e-12
                dst[k] = v
        with path.open("wb") as f:
            pickle.dump(merged,f)
    oracle = E.Oracle(D,O,str(path),workers=args.workers)
    # Resource envelope includes simultaneous 50% increases; all architectural
    # routes are evaluated after PFD classification. Costs remain reference.
    caps = np.asarray(E.cd.CAP,float)
    hours = np.asarray(E.cd.HOURS,float)
    envelope = {}
    costs = {}
    keys = set()
    for law,data in menus.items():
        fs, cs = E.cd.feasible(data,1.,sil,"none",scale=(1.5,1.5,1.5))
        envelope[law],costs[law] = fs,cs
        for a,f in fs.items():
            keys.update(key(a,i) for i in np.argwhere(f))
    groups = {}
    for a,d,o in keys:
        groups.setdefault(E.group_key(a,d,o),[]).append((a,d,o))
    # Complete generator groups in bounded batches, saving each checkpoint.
    batches = list(sorted(groups.items(), key=lambda z: str(z[0])))
    for j in range(0,len(batches),12):
        work = [k for _,g in batches[j:j+12] for k in g]
        oracle.check(work,thr)
        oracle.save()
        known = sum(oracle._status(k,thr) is not None for k in keys)
        state = dict(sil=sil,threshold=thr,keys=len(keys),classified=known,
                     complete=known==len(keys),generator_groups=len(batches),
                     groups_processed=min(j+12,len(batches)))
        (out/"coverage.json").write_text(json.dumps(state,indent=2))
        print(state,flush=True)
    assert all(oracle._status(k,thr) is not None for k in keys)
    accepted = {k for k in keys if oracle._status(k,thr)}
    rows, eqrows, bargains, frontier = [], [], [], []
    # Each profile is evaluated using its own financial and work allowances,
    # not the expanded envelope's normalised B values.
    def scenario(law, route, name, cash=(1,1,1), work=(1,1,1),
                 min_dc=0., max_dc=.99, min_rate=0., min_surv=3,
                 min_full=1, div=True, mod=True, sff_mode="nominal",
                 min_R=.70, max_trip=.01, min_avail=.999):
        data, cs = menus[law],costs[law]
        fs, cc = {}, {}
        for a, base in envelope[law].items():
            c=dict(cs[a])
            floor=c["hrs"]/(hours*np.asarray(work))
            floor[...,2]=np.maximum(floor[...,2],c["review"]/(600*work[2]))
            B=np.maximum(c["vals"]/(caps*np.asarray(cash)),floor)
            c.update(floor=floor,B=B,peak=B.max(-1),bsum=B.sum(-1),
                     adm=(B<=1+1e-10).all(-1))
            if route=="1H" and sff_mode in ("safe_low","safe_high"):
                lam,dc,mit,md=D.T
                z=(dc-.3)/.69
                ld=lam*(1+.10*z*z)
                ls=lam*(1+.08*z*z)*(.8 if sff_mode=="safe_low" else 1.25)
                table=np.array([[0,1,2],[1,2,3],[2,3,4],[3,4,4]])
                band=np.searchsorted([.6,.9,.99],(ls+dc*ld)/(ls+ld),side="right")
                eligible=table[band,min(a[1]-a[0],2)]>=sil
            else:
                eligible=E.cd.eligible(D,a,sil,route,sff_mode)
            dd=eligible&(D[:,1]>=min_dc)&(D[:,1]<=max_dc)&(D[:,0]>=min_rate)
            oo=(O[:,1]>=min_surv)&(O[:,0]>=min_full)
            phys=np.zeros(base.shape[:2],bool)
            for i in np.argwhere(base.any(-1)):
                phys[tuple(i)]=key(a,i) in accepted
            m=data[4][a]
            SM=E.cd.SM
            f=base&c["adm"]&dd[:,None,None]&oo[None,:,None]&phys[:,:,None]
            f&=(m[:,:,SM["channel_R1y"]]>=min_R)[:,:,None]
            f&=(m[:,:,SM["str"]]<=max_trip)[:,:,None]
            f&=(m[:,:,SM["availability"]]>=min_avail)[:,:,None]
            f&=(div or not a[3])&(mod or not a[2])
            fs[a],cc[a]=f,c
        z=E.s.global_pick(fs,cc)
        n=sum(int(f.sum()) for f in fs.values())
        def rec(z):
            if z is None:
                return {}
            a,i=z
            c=cc[a]
            v=oracle.cache[key(a,i)]
            return dict(architecture=E.pm.name(a),D_id=int(i[0]),O_id=int(i[1]),Q_id=int(i[2]),
                        rate=float(D[i[0],0]),dc=float(D[i[0],1]),
                        modularity=int(D[i[0],3]),surveillance=float(O[i[1],1]),
                        partial=float(O[i[1],2]),full=float(O[i[1],0]),
                        pfd=float(max(v.values())),cost=float(c["W"][i]),
                        peak=float(c["peak"][i]),D=float(c["B"][i][0]),
                        O=float(c["B"][i][1]),Q=float(c["B"][i][2]))
        row=dict(law=law,sil=sil,route=route,scenario=name,admitted=n,**rec(z))
        rows.append(row)
        if name!="reference" or z is None:
            return
        w0=cc[z[0]]["W"][z[1]]
        lim={a:f&(cc[a]["W"]<=1.1*w0+1e-7) for a,f in fs.items()}
        mm=E.s.global_pick(lim,cc,"peak")
        frontier.append(dict(law=law,sil=sil,route=route,rule="minimax",**rec(mm)))
        eqs={}
        for a,f in fs.items():
            if not f.any():
                continue
            i=E.s.pick(f,cc[a])
            frontier.append(dict(law=law,sil=sil,route=route,rule="family_min",admitted=int(f.sum()),**rec((a,i))))
            eq,_=E.s.eq(f,cc[a])
            eqs[a]=eq
            for j in np.argwhere(eq):
                eqrows.append(dict(law=law,sil=sil,route=route,**rec((a,tuple(j)))))
        a=z[0]
        if eqs[a].any():
            i=max((tuple(j) for j in np.argwhere(eqs[a])),
                  key=lambda i:(cc[a]["W"][i],cc[a]["peak"][i],tuple(-x for x in i)))
            ref=cc[a]["B"][i]
            # Reuse validated water filling on the completely classified set.
            for label, fset in (("unrestricted",fs),("owner_10pct",lim)):
                counts,best=E.cd.agreement(fset,cc,ref,caps)
                result=dict(law=law,sil=sil,route=route,reference=rec((a,i)),allowance=label,
                            strict_no_transfer=int(counts[0]),strict_transfer=int(counts[2]))
                if best is not None:
                    val,aa,ii,net,post=best
                    t=net-cc[aa]["vals"][ii]
                    dev=[]
                    for pl in range(3):
                        for idx in range(fset[aa].shape[pl]):
                            jj=list(ii);jj[pl]=idx;jj=tuple(jj)
                            if jj==ii or not fset[aa][jj]:
                                continue
                            m=cc[aa]["vals"][jj]+t
                            b=np.maximum(m/caps,cc[aa]["floor"][jj])
                            if (m<-1e-9).any() or (b>1+1e-10).any():
                                continue
                            if b[pl]<post[pl]-1e-10 or (abs(b[pl]-post[pl])<=1e-10 and m[pl]<net[pl]-1e-7):
                                dev.append(dict(player=pl,action=list(map(int,jj)),gain=float(post[pl]-b[pl])))
                    result.update(agreement=rec((aa,ii)),transfers=t.tolist(),
                                  post=post.tolist(),stable=not dev,deviations=dev)
                bargains.append(result)
    for law in menus:
        for route in ("1H","2H","none"):
            scenario(law,route,"reference")
            for j,department in enumerate(("development","operations","qualification")):
                for level in (.5,.75,1.25,1.5):
                    scale=[1.,1.,1.];scale[j]=level
                    for kind in ("money","hours","joint"):
                        scenario(law,route,f"{department}_{kind}_{level:g}",
                                 cash=scale if kind!="hours" else (1,1,1),
                                 work=scale if kind!="money" else (1,1,1))
            for name,kw in [
                ("surveillance_6m",dict(min_surv=6)),("surveillance_12m",dict(min_surv=12)),
                ("full_2y",dict(min_full=2)),("full_5y",dict(min_full=5)),
                ("dc_80",dict(max_dc=.8)),("dc_95",dict(max_dc=.95)),
                ("rate_floor_1e-6",dict(min_rate=1e-6)),
                ("no_diversity",dict(div=False)),("static_only",dict(mod=False)),
                ("channel_R_90",dict(min_R=.9)),("trip_0.003",dict(max_trip=.003)),
                ("availability_0.99999",dict(min_avail=.99999))]:
                scenario(law,route,name,**kw)
            if route=="1H":
                for mode in ("no_overhead","ccf_adjusted","safe_low","safe_high"):
                    scenario(law,route,"sff_"+mode,sff_mode=mode)
    def write(name, data):
        fields=list(dict.fromkeys(k for r in data for k in r))
        with (out/name).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(data)
    write("capabilities.csv",rows)
    write("architecture_selections.csv",frontier)
    write("equilibria.csv",eqrows)
    (out/"adverse_gne_agreements.json").write_text(json.dumps(bargains,indent=2))
    oracle.save()
    oracle.pool.close();oracle.pool.join()
    print("Complete",len(rows),"capability cases",len(eqrows),"equilibria",flush=True)


if __name__=="__main__":
    main()
