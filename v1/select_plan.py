"""Choose an equilibrium for a specified three-player fallback and effort model."""
import argparse,json
from game import *
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('case',choices=[3,4],type=int)
p.add_argument('target',type=float,help='Subsystem allocation before 10 percent reserve')
p.add_argument('law',choices=laws)
p.add_argument('reference',help='DOQ, ODQ, or a feasible ID such as 4-62-69-1')
p.add_argument('--rule',choices=['strict','weak','pareto'],default='strict')
p.add_argument('--parameters',nargs=7,type=float,default=default,metavar=tuple(labels))
p.add_argument('--min-rate',type=float,default=3e-7)
p.add_argument('--max-dc',type=float,default=.99)
args=p.parse_args()
if not 1e-6<=args.target<=.01:p.error('Target outside study range')
if not all(np.isfinite(t) and t>0 for t in args.parameters) or args.parameters[-1]>.99/.28:
    p.error('Use positive finite factors with a valid automation fraction.')
risk=readrisk()
risk[:,(D[:,0]<args.min_rate)|(D[:,1]>args.max_dc),:]=np.nan
model=Menu(risk,args.case,args.law,args.target)
out=model.solve(args.parameters,details=True)
if isinstance(out,dict):
    print('No feasible plan.' if not out['feasible'] else 'No pure equilibrium.')
    raise SystemExit
result,ix,eq,e=out
refid=result[args.reference] if args.reference in ['DOQ','ODQ'] else args.reference
if model.id.get(refid) not in set(ix):p.error('Reference is infeasible or unknown.')
ref=model.id[refid]
gains=e[ref]-e[eq]
mask=gains.min(1)>=-tol
if args.rule=='strict':mask=gains.min(1)>tol
if args.rule=='pareto':mask &= gains.max(1)>tol
chosen=pick(eq[mask],e.max(1),e.sum(1))
def show(i):
    a,d,o,q=model.X[i]
    return dict(id=code(model.X[i]),vote=str(names[a]),rate=float(D[d,0]),DC=float(D[d,1]),
        enhanced_common_cause=bool(D[d,2]),modular=bool(D[d,3]),full_years=float(O[o,0]),
        surveillance_months=float(O[o,1]),partial_months=float(O[o,2]),enhanced_test=bool(O[o,3]),
        fast=bool(O[o,4]),stock=bool(O[o,5]),online=bool(O[o,6]),assisted=bool(q),
        effort=e[i].tolist(),peak=float(e[i].max()),PFD=float(model.pfd[i]),stable=bool(i in eq))
print(json.dumps(dict(feasible=len(ix),equilibria=len(eq),accepted=int(mask.sum()),reference=show(ref),
    best_before_participation=show(model.id[result['best']]),rule=args.rule,
    selected=show(chosen) if chosen is not None else None,
    gains=(e[ref]-e[chosen]).tolist() if chosen is not None else None),indent=2))
