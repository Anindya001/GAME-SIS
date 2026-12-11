"""Selected-policy coupled PFD check; not a global coupled re-screen."""
from collaborative_design import ROOT,pm
from coupled import cycle_pfd
import pandas as pd


def main():
    p=pd.read_csv(ROOT/'data'/'collab_policies.csv')
    p=p[(p.menu=='extended')&(p.route=='1H')&(p.rule.isin(['least_cost','minimax','max_min_margin','design_first','operations_first']))]
    rows=[]
    for r in p.itertuples():
        a=(int(r.k),int(r.N),int(r.modified),int(r.diverse))
        d=(r.lambda_class,r.DC,r.CCF_control,0.)
        o=(r.full_PTI_years,r.surveillance_months,r.partial_PTI_months,r.enhanced_test,r.fast_repair,r.stock,r.online_test)
        for variant,structural in [('all_leg',False),('pair_and_all_leg',True)]:
            values=[cycle_pfd(a,d,o,j,.99,1e-4,structural,True) for j in range(len(pm.SC))]
            exact=max(values)
            rows.append(dict(sil=r.sil,target=r.target,rule=r.rule,architecture=r.architecture,variant=variant,additive=r.pfd,coupled=exact,ratio=exact/r.pfd,passes=exact<=.9*r.target,worst_scenario=int(values.index(exact))))
        print(r.sil,r.rule,r.architecture,rows[-1]['coupled'],rows[-1]['passes'],flush=True)
    pd.DataFrame(rows).to_csv(ROOT/'data'/'collab_coupled.csv',index=False)
if __name__=='__main__':main()
