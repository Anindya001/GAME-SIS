"""Exact budget events, fixed-profile attribution and deterministic tie-rule checks."""
from collections import defaultdict
from itertools import combinations, groupby, permutations
from pathlib import Path

import numpy as np
import pandas as pd

from compute_physics import SM
from governance import sequential
from threshold import build_menu
import physical_model as physical
import solve

ROOT = Path(__file__).resolve().parents[1]
LABELS = "DOQ"


def tie_solution(feasible, cost, reverse=False):
    """Count nodes with equal best (burden, own cost), before the index rule."""
    leaves = np.argwhere(feasible)
    counts = {}
    for axis in (2, 1, 0):
        idx = tuple(leaves.T)
        burden = cost["B"][idx][:,axis]
        totals = cost["vals"][idx][:,axis]
        identifiers = leaves[:,axis]
        order = np.lexsort(((-identifiers if reverse else identifiers), totals, burden,
                            *leaves[:,:axis].T[::-1]))
        leaves = leaves[order]
        same_parent = (leaves[1:,:axis] == leaves[:-1,:axis]).all(axis=1)
        first = np.r_[True, ~same_parent]
        runners = np.flatnonzero(first[:-1] & same_parent)
        tied = ((burden[order[runners]] == burden[order[runners+1]]) &
                (totals[order[runners]] == totals[order[runners+1]])).sum()
        counts[LABELS[axis]] = (int(first.sum()), int(tied))
        leaves = leaves[first]
    return tuple(leaves[0]), counts


def owner_key(cost, idx):
    return (cost["peak"][idx],cost["bsum"][idx],cost["W"][idx])


def cost_envelope(feasible, total, endpoint):
    """Fix selected actions in a subset while reoptimising the rest."""
    return {
        S: float(np.min(total[query][feasible[query]]))
        for r in range(4)
        for S in combinations(range(3),r)
        for query in [tuple(endpoint[i] if i in S else slice(None) for i in range(3))]
    }


def shapley(values):
    reductions = np.zeros(3)
    for order in permutations(range(3)):
        prefix = ()
        for dimension in order:
            next_prefix = tuple(sorted((*prefix,dimension)))
            reductions[dimension] += values[next_prefix]-values[prefix]
            prefix = next_prefix
    return reductions/6


def exact_budget(feasible, costs, reference, operations):
    """Process each distinct stored leaf cost, updating only affected histories."""
    events = sorted((float(costs[a]["W"][idx]), a, idx)
                    for a,f in feasible.items() for idx in map(tuple,np.argwhere(f))
                    if costs[a]["W"][idx] <= reference*1.22)
    q_best, o_list, d_list = {}, defaultdict(dict), defaultdict(dict)
    induced = {}
    central = None
    rows = []
    previous = None

    def player_key(a, x, i):
        return (costs[a]["B"][x][i], costs[a]["vals"][x][i],x[i])

    for money, group in groupby(events,key=lambda item:item[0]):
        for _,a,idx in group:
            d,o,q=idx
            key=owner_key(costs[a],idx)
            if central is None or key<central:
                central=key
            prefix=(a,d,o)
            if prefix in q_best and player_key(a,q_best[prefix],2)<=player_key(a,idx,2):
                continue
            q_best[prefix]=idx
            o_list[a,d][o]=idx
            continuation=min(o_list[a,d].values(),key=lambda x:player_key(a,x,1))
            if d_list[a].get(d)==continuation:
                continue
            d_list[a][d]=continuation
            induced[a]=min(d_list[a].values(),key=lambda x:player_key(a,x,0))
        # Preserve the architecture menu order when owner objectives tie exactly.
        a=min((a for a in feasible if a in induced),key=lambda a:owner_key(costs[a],induced[a]))
        idx=induced[a]
        signature=(a,idx,central[0])
        if signature!=previous:
            rows.append((money,(money/reference-1)*100,physical.name(a),*idx,
                         costs[a]["W"][idx],100*costs[a]["peak"][idx],
                         100*central[0],operations[idx[1],2]))
            previous=signature
    # Confirm the incremental result at every emitted breakpoint and at the reference cap.
    for money in [row[0] for row in rows]+[reference*1.1]:
        eligible={a:f&(costs[a]["W"]<=money) for a,f in feasible.items()}
        candidates={a:sequential(f,costs[a]) for a,f in eligible.items() if f.any()}
        a=min(candidates,key=lambda a:owner_key(costs[a],candidates[a]))
        last=max((row for row in rows if row[0]<=money),key=lambda row:row[0])
        assert np.isclose(costs[a]["W"][candidates[a]],last[6],atol=1e-8,rtol=0)
        assert candidates[a]==tuple(last[3:6])
    return len(set(event[0] for event in events)), rows


def main():
    design, operations, architectures, nominal, worst, costs, gates = build_menu()
    attribution_rows, coalition_rows, order_rows, ties, near_limit = [], [], [], [], []
    for p in physical.TARGETS:
        masks={a:gates[a]&(worst[a][:,:,SM["pfd"],None]<=.9*p) for a in architectures}
        masks={a:f for a,f in masks.items() if f.any()}
        band_counts = [0,0]
        for a in architectures:
            pfd=worst[a][:,:,SM["pfd"]]
            adm=gates[a].any(axis=-1)
            band_counts[0]+=int((adm&(pfd>=.8*.9*p)&(pfd<=.9*p)).sum())
            band_counts[1]+=int((adm&(pfd>.9*p)&(pfd<=1.2*.9*p)).sum())
        near_limit.append((p,*band_counts))
        selection=solve.global_pick(masks,costs)
        if selection is None:
            continue
        W0=costs[selection[0]]["W"][selection[1]]
        for rule in ("final","binding"):
            admissible = ({a:f&(costs[a]["W"]<=1.1*W0) for a,f in masks.items()}
                          if rule=="binding" else masks)
            for reverse in (False,True):
                results = []
                for a,f in admissible.items():
                    if not f.any():
                        continue
                    c=costs[a]
                    idx, counts = tie_solution(f,c,reverse)
                    if not reverse:
                        assert idx==sequential(f,c)
                    for player,(nodes,tied) in counts.items():
                        ties.append((p,rule,reverse,physical.name(a),player,nodes,tied))
                    results.append((a,idx))
                a,idx=min(results,key=lambda pair: owner_key(costs[pair[0]],pair[1])
                          if rule=="binding" else (costs[pair[0]]["W"][pair[1]],
                                                   *owner_key(costs[pair[0]],pair[1])[:2]))
                order_rows.append((p,rule,reverse,physical.name(a),*idx,costs[a]["W"][idx],
                                   costs[a]["peak"][idx],100*(costs[a]["W"][idx]/W0-1)))
                if rule=="final" and not reverse:
                    v=cost_envelope(masks[a],costs[a]["W"],idx)
                    phi=shapley(v)
                    assert min(phi)>=-1e-8
                    assert abs(v[()]-W0+phi.sum()-(v[(0,1,2)]-W0))<1e-7
                    attribution_rows.append((p,physical.name(a),v[()]-W0,*phi,v[(0,1,2)]-W0))
                    for subset,money in v.items():
                        coalition_rows.append((p,"".join(LABELS[i] for i in subset) or "empty",money))
        if p==.001:
            count, exact = exact_budget(masks,costs,W0,operations)
            print(f"Exact budget: {count:,} distinct leaf costs, {len(exact)} response breakpoints.")
    outputs={
        "shapley":(attribution_rows,"target architecture architecture_gap design operations qualification total_gap"),
        "coalitions":(coalition_rows,"target fixed minimum_cost"),
        "tie_counts":(ties,"target budget reverse architecture player nodes ties"),
        "tie_outcomes":(order_rows,"target budget reverse architecture d o q cost peak premium"),
        "near_limit_counts":(near_limit,"target below_ceiling above_ceiling"),
        "exact_budget":(exact,"threshold_cu allowance_pct architecture d o q issued_cost peak_pct central_pct partial_months"),
    }
    for name,(rows,columns) in outputs.items():
        pd.DataFrame(rows,columns=columns.split()).to_csv(ROOT/"data"/f"{name}.csv",index=False)

if __name__=="__main__":
    main()
