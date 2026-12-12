"""All equilibrium incumbents, consent costs, architecture switches and two-party diagnostics."""
from game import *
from itertools import combinations
def main():
    pfd=readrisk()
    incumbents=[];by_vote=[];allpairs=[];twos=[];sweeps=[];selected=[]
    for case,t in [(3,.001),(3,1e-4),(4,1e-5)]:
      for law in laws:
        g=Menu(pfd,case,law,t)
        r,ix,eq,e=g.solve(details=True)
        peak=e.max(1);total=e.sum(1)
        c=dict(screen=case,p=t,law=law)
        ref=g.id[r['ODQ']]
        pair_pass=[]
        for h in eq:
            z=g.X[h]
            info=dict(**c,incumbent=code(z),vote=names[z[0]],D=e[h,0],O=e[h,1],Q=e[h,2],peak=peak[h],PFD=g.pfd[h],operations_first=h==ref,best=code(z)==r['best'],agreement=code(z)==r.get('ODQ_improved'))
            delta=e[h]-e[eq]
            strict=eq[np.min(delta,axis=1)>tol]
            pareto=eq[(np.min(delta,axis=1)>=-tol)&(np.max(delta,axis=1)>tol)]
            within=strict[g.a[strict]==z[0]]
            win=pick(strict,peak,total)
            if win is not None:
                assert not np.any(np.min(e[win]-e[eq],axis=1)>tol)
                assert peak[win]<peak[h]
            for k in strict:
                allpairs.append(dict(**c,source=code(z),start=names[z[0]],destination=code(g.X[k]),end=names[g.a[k]],selected=k==win,drop=peak[h]-peak[k],gain_D=e[h,0]-e[k,0],gain_O=e[h,1]-e[k,1],gain_Q=e[h,2]-e[k,2]))
            blocks=0
            for i,j in combinations(range(3),2):
                l=3-i-j
                candidates=ix[(g.a[ix]==z[0])&(g.X[ix,l+1]==z[l+1])]
                dd=e[h]-e[candidates]
                good=dd[:,[i,j]].min(1)>tol
                blocks+=int(good.any())
                twos.append(dict(**c,plan=code(z),coalition='DOQ'[i]+'DOQ'[j],tested=len(candidates)-1,strict=good.sum(),max_min=dd[:,[i,j]].min(1).max()))
            incumbents.append(dict(**info,n_strict=len(strict),n_pareto=len(pareto),within=len(within),blocks=blocks,choice=code(g.X[win]) if win is not None else '',end=names[g.a[win]] if win is not None else '',peak_saving=peak[h]-peak[win] if win is not None else 0))
        for a in range(len(A)):
            I=ix[g.a[ix]==a];J=eq[g.a[eq]==a];w=pick(J,peak,total)
            gains=(e[ref]-e[J]).min(1)
            by_vote.append(dict(**c,vote=names[a],feasible=len(I),stable=len(J),best=code(g.X[w]) if w is not None else '',peak=peak[w] if w is not None else np.nan,margin=gains.max() if len(J) else np.nan,strict=sum(gains>tol)))
        for label in ['joint','best','ODQ','ODQ_improved']:
            if not r.get(label):continue
            h=g.id[r[label]]
            selected.append(dict(**c,label=label,plan=code(g.X[h]),vote=names[g.a[h]],D=e[h,0],O=e[h,1],Q=e[h,2],peak=peak[h],sum_work=total[h],PFD=g.pfd[h],stable=h in eq,extra_vs_joint=peak[h]-r['joint_peak'],extra_vs_stable=peak[h]-r['peak']))
    for case,law in product([3,4],laws):
        f=pd.read_csv(OUT/f'events_{case}_{law}.csv',float_precision='round_trip').fillna('')
        for k in ('best','ODQ_improved'):
            changes=f[k].ne(f[k].shift())
            s=f[changes]
            for ix,(_,v) in enumerate(s.iterrows()):
                lo=max(1e-6,v.target);hi=s.iloc[ix+1].target if ix+1<len(s) else .01
                if lo<hi:
                    sweeps.append(dict(screen=case,law=law,rule=k,lo=lo,hi=hi,plan=v[k],vote=names[int(v[k].split('-')[0])] if v[k] else '-'))
    for key,records in [('incumbents',incumbents),('architecture',by_vote),('agreements',allpairs),('coalitions',twos),('choice_intervals',sweeps),('benchmarks',selected)]:
        pd.DataFrame(records).to_csv(OUT/(key+'.csv'),index=False)
if __name__=='__main__':main()
