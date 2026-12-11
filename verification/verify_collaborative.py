"""Check generated collaborative study records without rerunning the physics."""
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data'
C=np.array([35000.,40000.,30000.]);H=np.array([6000.,1200.,4000.])
checks=0

def ck(condition,label):
    global checks
    assert bool(condition),label
    checks+=1

def main():
    counts=pd.read_csv(DATA/'collab_counts.csv')
    p=pd.read_csv(DATA/'collab_policies.csv')
    a=pd.read_csv(DATA/'collab_agreements.csv')
    m=pd.read_csv(DATA/'collab_map.csv')
    v=pd.read_csv(DATA/'collab_scenarios.csv')
    for t,expected in [(counts,12),(p,116),(a,66),(m,615),(v,216)]:ck(len(t)==expected,'record count')
    ref=counts[(counts.menu=='reference')&(counts.route=='none')]
    ck(list(ref.admitted)==[11028,148],'reference admitted')
    ref=p[(p.menu=='reference')&(p.route=='none')&(p.rule=='least_cost')]
    ck(np.allclose(ref.total,[36299.30444614565,59989.33175869108]),'reference cost')
    table=np.array([[0,1,2],[1,2,3],[2,3,4],[3,4,4]])
    for t in (p,a,m,v):
        for r in t[t.architecture!='none'].itertuples():
            ck(r.pfd<=.9*r.target+1e-14,'PFD ceiling')
            ck(r.availability>=.999-1e-12,'availability')
            ck(r.str<=.01+1e-12,'spurious trips')
            ck(r.mission_lb>=.99-1e-12,'mission')
            ck(r.channel_R1y>=.7-1e-12,'channel reliability')
            ck(r.restoration24>=.45-1e-12,'restoration')
            ck(r.lco_worst<=.001+1e-12,'LCO')
            ck(r.peak<=1+1e-10,'capacity')
            ck(np.isclose(r.total,r.D_cost+r.OM_cost+r.Q_cost),'cost sum')
            if r.route=='2H':ck(r.DC>=.6 and r.hft_channel>=r.sil-2,'2H proxy')
            if r.route=='1H':
                sf=r.sff_nominal
                if getattr(r,'scenario','')=='sff_no_overhead':sf=(1+r.DC)/2
                if getattr(r,'scenario','')=='sff_ccf_adjusted':sf=r.sff_ccf_adjusted
                ck(table[np.searchsorted([.6,.9,.99],sf,side='right'),min(int(r.hft_channel),2)]>=r.sil,'1H proxy')
            if hasattr(r,'W0') and (getattr(r,'rule','') in ('minimax','max_min_margin') or getattr(r,'captype','')=='owner_10pct'):
                ck(r.total<=1.1*r.W0+1e-7,'owner cap')
            if hasattr(r,'post_D'):
                ref=np.array([r.ref_D,r.ref_O,r.ref_Q]);post=np.array([r.post_D,r.post_O,r.post_Q]);net=np.array([r.net_D,r.net_O,r.net_Q]);tr=np.array([r.transfer_D,r.transfer_O,r.transfer_Q]);floor=np.array([r.D_initial_hours,r.OM_annual_hours,r.Q_initial_hours])/H;floor[2]=max(floor[2],r.Q_review_hours/600.)
                ck(np.all(post<ref),'strict participation');ck(np.all(net>=0),'nonnegative charges');ck(np.isclose(net.sum(),r.total),'net cost sum');ck(abs(tr.sum())<1e-6,'zero-sum transfers');ck(np.allclose(post,np.maximum(net/C,floor)),'physical workload floors');ck(np.isclose(r.nash,np.prod(ref-post),rtol=1e-8,atol=1e-16),'Nash product')
    print(f'{checks} generated-record checks passed. Not independent validation of the physical model.')
if __name__=='__main__':main()
