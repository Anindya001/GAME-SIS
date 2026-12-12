"""Diagnostic complexity, test intervals and shares for the worked example."""
from game import *
risk=readrisk()
data=[]
for law in laws:
    h=Menu(risk,3,law,.001)
    r,ix,eq,util=h.solve(details=True)
    assert r['ODQ']=='4-82-277-0' and r['ODQ_improved']=='2-86-181-0' and r['ODQ_strict']==1
    for a,d,o,q in [(2,d,181,0) for d in [82,86,90,94]]+[(2,86,t,0) for t in [277,261,229]]+[(2,90,277,0),(4,82,277,0)]:
        x=(a,d,o,q)
        _,N,_,_=A[a]
        lam,c,ccf,mod=D[d]
        L,S,T,enh,fast,stock,on=O[o]
        g=np.log10(.70/(1-c))
        z=(c-.30)/.69
        covI=(.985 if enh else .95) if T<12*L else (.65 if enh else .45)
        def shares(dc,cov):
            shares=[dc,(1-dc)*cov,(1-dc)*(1-cov)]
            assert abs(sum(shares)-1)<1e-13
            return shares
        diag,partial,full=shares(c,covI)
        cd,cp,cf=shares(c/2,.8*covI if T<12*L else .5*covI)
        hours=M['hours_'+law][x]
        review=M['review_'+law][x]
        wd,wo,wq=hours/[6000,1200,4000]
        wq=max(wq,review/600)
        jd,jo,jq=M[law][x]/money
        i=h.id.get(code(x),-1)
        data.append(dict(law=law,plan=code(x),vote=names[a],DC=c,PTI_months=L*12,S=S,T=T,
               diag=diag,interim=partial,full_only=full,common_diag=cd,common_interim=cp,common_full_only=cf,
               diag_hardware=350*N*g*g,lambda_D=lam*(1+.10*z*z),PFD=risk[a,d,o],
               spur=M['str'][a,d,o],wD=wd,wO=wo,wQ=wq,JD_ratio=jd,JO_ratio=jo,JQ_ratio=jq,
               SFF_ok=eligible(3)[a,d],PFD_ok=risk[a,d,o]<=.0009,feasible=i in ix,stable=i in eq))
out=pd.DataFrame(data)
assert len(out)==18
assert all(out.query("plan=='2-86-181-0'").stable)
assert all(out.query("plan=='2-90-277-0'").feasible)
assert not out.query("plan=='2-90-277-0'").stable.any()
out.to_csv(OUT/'diagnostic_costs.csv',index=False)
print('Checked coverage, technology, timing and costs across both laws')
