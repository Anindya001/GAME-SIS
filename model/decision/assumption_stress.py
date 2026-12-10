"""Additional sensitivity of the *stored selected profiles*. No full-menu reoptimisation.
The original R6 modules and outputs are not modified. Each variation re-evaluates all
nine declared scenarios for a fixed design/maintenance/qualification profile.
Cost-only changes reuse the physical evaluation. The bounded-case shortlist is
reranked subject to its recomputed restricted-pool least-cost +10% cap.
"""
from pathlib import Path
import inspect, itertools
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import model as m
import solve as s
R=Path(__file__).resolve().parent/'results'; F=R.parent/'figures'
base_params=inspect.getsource(m.params);base_phys=inspect.getsource(m.physics_group);base_cost=inspect.getsource(s.costs)
# Each pair is a declared alternative to the existing literal, not a statistical interval.
# Use exact replacements with counts asserted to avoid silent changes if the model evolves.
variants={
 'CCF mitigation factor':('params',[('.003,.02','.0015,.02')],[('.003,.02','.006,.02')]),
 'Diversity CCF residual':('params',[('(.20 if family==2','(.10 if family==2')],[('(.20 if family==2','(.40 if family==2')]),
 'Common diagnostic credit':('params',[('dc_c=.5*dc','dc_c=.25*dc')],[('dc_c=.5*dc','dc_c=.75*dc')]),
 'Common test coverage':('physics',[('qcs=.5*qs;qcp=.8*qp','qcs=.25*qs;qcp=.4*qp')],[('qcs=.5*qs;qcp=.8*qp','qcs=.75*qs;qcp=1.0*qp')]),
 'Routine test uncovered fraction':('params',[('qs=(.65 if enh else .45)-(.05 if service else 0);qp=(.985 if enh else .95)-(.02 if service else 0)','qs=1-.5*(1-((.65 if enh else .45)-(.05 if service else 0)));qp=1-.5*(1-((.985 if enh else .95)-(.02 if service else 0)))')],[('qs=(.65 if enh else .45)-(.05 if service else 0);qp=(.985 if enh else .95)-(.02 if service else 0)','qs=1-1.5*(1-((.65 if enh else .45)-(.05 if service else 0)));qp=1-1.5*(1-((.985 if enh else .95)-(.02 if service else 0)))')]),
 'Restoration duration':('params',[('tau=(4 if fast else 24)','tau=.5*(4 if fast else 24)')],[('tau=(4 if fast else 24)','tau=2*(4 if fast else 24)')]),
 'Shared logic PFD':('physics',[('5e-8 if sc[0]','2.5e-8 if sc[0]'),("else 1e-7);voter_str","else 5e-8);voter_str")],[('5e-8 if sc[0]','1e-7 if sc[0]'),("else 1e-7);voter_str","else 2e-7);voter_str")]),
 'Shared logic spurious rate':('physics',[('voter_str=.001 if','voter_str=.0005 if'),("else .002\n","else .001\n")],[('voter_str=.001 if','voter_str=.002 if'),("else .002\n","else .004\n")]),
 'Trip recovery hours':('physics',[('outage=off+48*str_','outage=off+24*str_')],[('outage=off+48*str_','outage=off+96*str_')]),
 'Diagnostic false alarm':('params',[('alarm=(.0003+.002*','alarm=.5*(.0003+.002*')],[('alarm=(.0003+.002*','alarm=2*(.0003+.002*')]),
 'Test duration':('physics',[('durS=.25+.15*enh;durP=1+.5*enh;durF=2.+enh','durS=.5*(.25+.15*enh);durP=.5*(1+.5*enh);durF=.5*(2.+enh)')],[('durS=.25+.15*enh;durP=1+.5*enh;durF=2.+enh','durS=2*(.25+.15*enh);durP=2*(1+.5*enh);durF=2*(2.+enh)')]),
 'Test-induced trip allowance':('physics',[('tests*2e-6','tests*1e-6')],[('tests*2e-6','tests*4e-6')]),
 'Diagnostic hardware overhead':('params',[('1+.10*','1+.05*'),('1+.08*','1+.04*')],[('1+.10*','1+.20*'),('1+.08*','1+.16*')]),
 'Discount rate':('cost',[('1.04**(-years)','1.02**(-years)')],[('1.04**(-years)','1.08**(-years)')]),
 'Development labour':('cost',[('initD=80*','initD=40*')],[('initD=80*','initD=160*')]),
 'Qualification automation efficiency':('cost',[('1-.28*auto','1-.14*auto'),('1-.45*auto','1-.225*auto')],[('1-.28*auto','1-.42*auto'),('1-.45*auto','1-.675*auto')]),
 'Obsolescence mitigation effectiveness':('cost',[('1-.55*mod','1-.275*mod'),('1-.55*stock','1-.275*stock'),('1-.20*mod','1-.10*mod'),('1-.5*mod','1-.25*mod'),('1-.30*auto','1-.15*auto')],[('1-.55*mod','1-.825*mod'),('1-.55*stock','1-.825*stock'),('1-.20*mod','1-.30*mod'),('1-.5*mod','1-.75*mod'),('1-.30*auto','1-.45*auto')]),
}
def replace(source,pairs):
 for old,new in pairs:
  if old not in source:raise ValueError(old)
  source=source.replace(old,new)
 return source

def funcs(kind='',pairs=[]):
 ns=dict(vars(m));exec(replace(base_params,pairs) if kind=='params' else base_params,ns);exec(replace(base_phys,pairs) if kind=='physics' else base_phys,ns)
 cs=dict(vars(s));exec(replace(base_cost,pairs) if kind=='cost' else base_cost,cs)
 return ns['physics_group'],cs['costs']

def phy(row,func):
 a=tuple(int(getattr(row,k)) for k in ['k','N','modified','diverse']); D=np.array([[getattr(row,k) for k in ['lambda_class','DC','CCF_control','modularity']]],float);O=np.array([[getattr(row,k) for k in ['full_PTI_years','surveillance_months','partial_PTI_months','enhanced_test','fast_repair','stock','online_test']]],float)
 v=np.stack([func(D,O,[a],sc)[a][0,0] for sc in m.SC]); nom=v[0][None,None,:]; worst={key:(v[:,m.MI[key]].min() if key in ['availability','mission_lb','channel_R1y','restoration24'] else v[:,m.MI[key]].max()) for key in ['pfd','str','availability','mission_lb','channel_R1y','restoration24','mttr','outage']}
 return a,D,O,nom,worst

def result(row,group,variant,phys,cf):
 a,D,O,nom,worst=phys; c=cf(a,D,O,nom); q=int(row.Q_id); i=(0,0,q); b=c['B'][i]; W=c['W'][i]; g=s.REF
 fail=[]
 if worst['pfd']>row.target*(1-g['reserve']):fail.append('PFD')
 for metric,gate in [('availability','avail'),('mission_lb','mission'),('channel_R1y','chR'),('restoration24','rest')]:
  if worst[metric]<g[gate]:fail.append(metric)
 if worst['str']>g['strmax']:fail.append('STR')
 if max(b)>1+1e-12:fail.append('resources')
 return dict(case=row.case,target=row.target,architecture=row.architecture,profile_id=f'{int(row.D_id)}-{int(row.O_id)}-{q}',factor=group,variant=variant,**worst,total=W,D_burden=b[0],OM_burden=b[1],Q_burden=b[2],peak=max(b),spread=max(b)-min(b),gate_pass=int(not fail),limiting_gates=';'.join(fail))

def run():
 p=pd.read_csv(R/'principal.csv');p=p[p.criterion=='minimax_10pct'].assign(case='reference');c=pd.read_csv(R/'conditional_candidates.csv');c=c[(c.case=='bounded_channel_technology')&(c.target==1e-5)&(c.criterion=='architecture_minimax_10pct')];c=c.assign(case='bounded_1e-5');rows=pd.concat([p,c],ignore_index=True); out=[]; f,cost=funcs();base=[]
 for row in rows.itertuples(index=False):
  ph=phy(row,f);base.append(ph);z=result(row,'baseline','reference',ph,cost);out.append(z)
  assert abs(z['pfd']-row.pfd)<2e-12 and abs(z['total']-row.total)<1e-5 and abs(z['peak']-row.peak)<1e-8,(row.architecture,z,row.pfd,row.total)
 for factor,(kind,low,high) in variants.items():
  for label,changes in [('low',low),('high',high)]:
   pf,cf=funcs(kind,changes)
   for i,row in enumerate(rows.itertuples(index=False)):
    ph=base[i] if kind=='cost' else phy(row,pf);out.append(result(row,factor,label,ph,cf))
  print(factor,flush=True)
 d=pd.DataFrame(out);d.to_csv(R/'assumption_stress.csv',index=False)
 # restricted shortlist reranking, not new global optima.
 q=d[d.case=='bounded_1e-5']; rr=[]
 for (factor,var),sub in q.groupby(['factor','variant'],sort=False):
  ok=sub[sub.gate_pass==1];eligible=ok[ok.total<=1.1*ok.total.min()+1e-7];winner=eligible.sort_values(['peak','total']).head(1)
  rr.append(dict(factor=factor,variant=var,passing=len(ok),architecture=winner.architecture.iloc[0] if len(winner) else 'none',peak=winner.peak.iloc[0] if len(winner) else np.nan,total=winner.total.iloc[0] if len(winner) else np.nan))
 pd.DataFrame(rr).to_csv(R/'assumption_shortlist_rerank.csv',index=False)
 # Plot relative PFD stress and peak for reference selected profiles, as robust across fixed profiles.
 base=d[d.factor=='baseline'][['case','target','architecture','profile_id','pfd','peak','total']]; z=d[d.factor!='baseline'].merge(base,on=['case','target','architecture','profile_id'],suffixes=('','_base'));z['pfd_ratio']=z.pfd/z.pfd_base;z['peak_delta']=100*(z.peak-z.peak_base);z['cost_delta']=100*(z.total/z.total_base-1)
 summary=z.groupby('factor',sort=False).agg(min_PFD_ratio=('pfd_ratio','min'),max_PFD_ratio=('pfd_ratio','max'),min_peak_change_pp=('peak_delta','min'),max_peak_change_pp=('peak_delta','max'),min_cost_change_pct=('cost_delta','min'),max_cost_change_pct=('cost_delta','max'),failures=('gate_pass',lambda a:(a==0).sum()),evaluations=('gate_pass','size')).reset_index();summary.to_csv(R/'assumption_stress_summary.csv',index=False)
 plt.rcParams.update({'font.size':10,'font.family':'serif','pdf.fonttype':42});fig,axs=plt.subplots(1,2,figsize=(11.8,7.0),layout='constrained');y=np.arange(len(summary));ax=axs[0];ax.hlines(y,summary.min_PFD_ratio,summary.max_PFD_ratio,color='C0',lw=2.5);ax.scatter(summary.min_PFD_ratio,y,s=12,color='C0');ax.scatter(summary.max_PFD_ratio,y,s=12,color='C0');ax.axvline(1,color='0.4',ls='--');ax.set_xscale('log');ax.set_yticks(y,summary.factor);ax.invert_yaxis();ax.set_xlabel('Worst-scenario PFD / reference PFD');ax.grid(axis='x',alpha=.25);ax=axs[1];ax.hlines(y,summary.min_peak_change_pp,summary.max_peak_change_pp,color='C1',lw=2.5);ax.scatter(summary.min_peak_change_pp,y,s=12,color='C1');ax.scatter(summary.max_peak_change_pp,y,s=12,color='C1');ax.axvline(0,color='0.4',ls='--');ax.set_yticks(y,summary.factor);ax.invert_yaxis();ax.set_xlabel('Peak burden change (percentage points)');ax.grid(axis='x',alpha=.25);fig.suptitle('Selected-profile sensitivity: ranges over ten fixed engineering profiles\nEach factor varied independently; no re-optimisation');fig.savefig(F/'24_assumption_stress.pdf');fig.savefig(F/'24_assumption_stress.png',dpi=300);plt.close(fig)
 print('Stress rows',len(d),'baseline checks',len(base),'gate failures',int((d.gate_pass==0).sum()))
if __name__=='__main__':run()
