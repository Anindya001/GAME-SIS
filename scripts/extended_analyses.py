"""Screening, architecture, margin, counterfactual, benchmark and sensitivity analyses.

Every function rebuilds the bounded GAME-SIS screen of threshold.build_menu, with
optional multipliers on the physical and economic inputs, and writes one CSV per
analysis into data/:

    architecture_funnel.csv     screening counts per target and architecture
    architecture_competitors.csv best profile of every admissible architecture
    alternative_objectives.csv  dispersion and dependability-margin objectives
    rams_margins.csv            normalised margins of the four 2oo3 decisions
    counterfactual.csv          hardware/diagnostics/test decomposition at 1e-3
    physical_tradeoff.csv       2oo3 screened PFD against base rate and interval
    qualification_activity.csv  order premiums under reduced qualification capacity
    benchmarks.csv              analytical and IEC 61508-6 comparisons
    joint_sensitivity.csv       joint physical-economic-organisational sample

Run from the paper folder with PYTHONPATH holding model/dependability and model/decision.
"""
from itertools import permutations
from math import comb
from pathlib import Path
import argparse

import numpy as np
import pandas as pd
from scipy.stats import qmc

import physical_model as pm
import solve as s
from compute_physics import MIN, SCREEN, SM
from governance import sequential

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
LIMITS = dict(pfd=None, availability=s.REF["avail"], mission_lb=s.REF["mission"],
              str=s.REF["strmax"], channel_R1y=s.REF["chR"],
              restoration24=s.REF["rest"])
PLAYERS = "DOQ"


# --------------------------------------------------------------------------
# Screen with multipliers
# --------------------------------------------------------------------------
def physics(rate=1., ccf=1., qfull=.99, human_error=1e-4, repair=1.):
    """Nominal metrics, scenario worst case and LCO entries for the 12 votes."""
    D, O = pm.menus()
    did = np.flatnonzero((D[:, 0] >= 1e-6) & (D[:, 1] <= .8))
    oid = np.flatnonzero(O[:, 1] >= 3)
    D, O = D[did], O[oid]
    votes = [a for a in pm.ARCH if a[1]-a[0] >= 1]
    scenarios = [(n, r*rate, b*ccf, sv, sf) for n, r, b, sv, sf in pm.SC]
    original = pm.params

    def params(D_, O_, family, sc):
        out = list(original(D_, O_, family, sc))
        out[8] = out[8]*repair
        return tuple(out)

    pm.params = params
    try:
        nom, worst, lco = {}, {}, {}
        for div in (0, 1):
            group = [a for a in votes if a[3] == div]
            for j, sc in enumerate(scenarios):
                v = pm.physics_group(D, O, group, sc, qfull=qfull, human_error=human_error)
                for a, z in v.items():
                    w = z[:, :, [pm.MI[x] for x in SCREEN]]
                    l = z[:, :, pm.MI['lco_entries']]
                    if j == 0:
                        nom[a], worst[a], lco[a] = z, w.copy(), l.copy()
                    else:
                        lco[a] = np.maximum(lco[a], l)
                        for k, m in enumerate(SCREEN):
                            op = np.minimum if m in MIN else np.maximum
                            worst[a][:, :, k] = op(worst[a][:, :, k], w[:, :, k])
    finally:
        pm.params = original
    return D, O, votes, nom, worst, lco


def economics(D, O, votes, nom, worst, lco, cap=(1., 1., 1.), hours=(1., 1., 1.),
              review=1., **factors):
    """Costs and engineering gates; factors pass to solve.costs."""
    capacity = pm.CAP*np.asarray(cap)
    hour_cap = pm.HOURS*np.asarray(hours)
    saved = s.QH_CAP
    s.QH_CAP = pm.QH_CAP*review
    try:
        costs, gates = {}, {}
        for a in votes:
            c = s.costs(a, D, O, nom[a], cap=capacity, hcap=hour_cap, **factors)
            charge = 250000*nom[a][:, :, pm.MI['lco_entries'], None]*factors.get("trip", 1.)
            c['vals'][..., 1] += charge
            c['W'] += charge
            c['trip'] = c['trip']+charge
            c['B'][..., 1] = np.maximum(c['vals'][..., 1]/capacity[1], c['hrs'][..., 1]/hour_cap[1])
            c['bsum'] = c['B'].sum(-1)
            c['peak'] = c['B'].max(-1)
            c['spread'] = np.ptp(c['B'], axis=-1)
            c['adm'] &= (c['peak'] <= 1+1e-12)
            gates[a] = s.base_gate(a, worst[a], c, O, s.REF) & (lco[a][:, :, None] <= .001)
            costs[a] = c
    finally:
        s.QH_CAP = saved
    return costs, gates


def rams_gate(a, worst, lco, O):
    """Physical requirements other than PFD, without departmental capacities."""
    k, n, b, v = a
    on = O[:, 6].astype(bool)[None, :]
    m = lambda q: worst[a][:, :, SM[q]]
    g = s.REF
    return (((on == 0) | (n > k)) & (m('mission_lb') >= g['mission']) & (m('availability') >= g['avail'])
            & (m('str') <= g['strmax']) & (m('channel_R1y') >= g['chR'])
            & (m('restoration24') >= g['rest']) & (lco[a] <= .001))


def backwards(feasible, cost, order):
    leaves = np.argwhere(feasible)
    for stage in range(2, -1, -1):
        player = order[stage]
        parents = leaves[:, order[:stage]]
        index = tuple(leaves.T)
        keys = (leaves[:, player], cost["vals"][index][:, player],
                cost["B"][index][:, player], *parents.T[::-1])
        ranked = leaves[np.lexsort(keys)]
        prefix = ranked[:, order[:stage]]
        first = np.r_[True, (prefix[1:] != prefix[:-1]).any(axis=1)]
        leaves = ranked[first]
    return tuple(leaves[0])


def decisions(feasible, costs):
    """Central least cost, final-check outcome per order, binding-cap outcome."""
    feasible = {a: f for a, f in feasible.items() if f.any()}
    least = s.global_pick(feasible, costs)
    if least is None:
        return None
    W0 = costs[least[0]]["W"][least[1]]
    orders = {}
    for order in permutations(range(3)):
        out = []
        for a, f in feasible.items():
            idx = backwards(f, costs[a], order)
            out.append((costs[a]["W"][idx], costs[a]["peak"][idx], a, idx))
        orders["".join(PLAYERS[i] for i in order)] = min(out, key=lambda z: z[:2])
    capped = {a: f & (costs[a]["W"] <= 1.1*W0+1e-7) for a, f in feasible.items()}
    cand = [(a, sequential(f, costs[a])) for a, f in capped.items() if f.any()]
    b, y = min(cand, key=lambda z: tuple(costs[z[0]][k][z[1]] for k in ("peak", "bsum", "W")))
    return dict(least=least, W0=W0, orders=orders, binding=(b, y))


def margins(a, d, o, worst, p):
    """Normalised margins: 1-y/ymax for upper limits, (y-ymin)/(1-ymin) for lower."""
    w = worst[a][d, o]
    out = dict(m_pfd=1-w[SM['pfd']]/p, m_str=1-w[SM['str']]/s.REF['strmax'])
    for key, limit in (("availability", s.REF["avail"]), ("mission_lb", s.REF["mission"]),
                       ("channel_R1y", s.REF["chR"]), ("restoration24", s.REF["rest"])):
        out["m_"+key] = (w[SM[key]]-limit)/(1-limit)
    return out


def describe(a, idx, D, O, nom, worst, costs, p):
    d, o, q = idx
    lam, dc, mit, mod = D[d]
    L, ts, tp, enh, fast, stock, on = O[o]
    c = costs[a]
    k, n = a[0], a[1]
    tests = n*(12/ts)
    row = dict(architecture=pm.name(a), D_id=d, O_id=o, Q_id=q, lambda_class=lam, DC=dc,
               CCF_control=int(mit), surveillance_months=ts, partial_months=tp, full_years=L,
               enhanced=int(enh), fast_repair=int(fast), stock=int(stock), online=int(on),
               qualification=['manual', 'automated'][q], pfd=worst[a][d, o, SM['pfd']],
               availability=worst[a][d, o, SM['availability']],
               mission=worst[a][d, o, SM['mission_lb']], str=worst[a][d, o, SM['str']],
               channel_R1y=worst[a][d, o, SM['channel_R1y']],
               restoration24=worst[a][d, o, SM['restoration24']],
               channel_tests_per_year=tests,
               D_cost=c['vals'][idx][0], O_cost=c['vals'][idx][1], Q_cost=c['vals'][idx][2],
               cost=c['W'][idx], B_D=c['B'][idx][0], B_O=c['B'][idx][1], B_Q=c['B'][idx][2],
               peak=c['peak'][idx], spread=c['spread'][idx])
    row.update(margins(a, d, o, worst, .9*p))
    return row


# --------------------------------------------------------------------------
# 1. Funnel, feasibility matrix and competitors
# --------------------------------------------------------------------------
def funnel(D, O, votes, nom, worst, lco, costs, gates):
    rows, comp, alt = [], [], []
    for p in pm.TARGETS:
        ceiling = .9*p
        feasible = {a: gates[a] & (worst[a][:, :, SM['pfd'], None] <= ceiling) for a in votes}
        dec = decisions(feasible, costs)
        W0 = dec["W0"] if dec else np.nan
        for a in votes:
            pfd = worst[a][:, :, SM['pfd']] <= ceiling
            rams = pfd & rams_gate(a, worst, lco, O)
            prof = np.repeat(rams[:, :, None], 2, axis=2)
            capped = prof & costs[a]['adm']
            competitive = feasible[a] & (costs[a]['W'] <= 1.1*W0+1e-7) if dec else feasible[a] & False
            seq = sequential(feasible[a], costs[a]) if feasible[a].any() else None
            row = dict(target=p, architecture=pm.name(a), physical=pfd.size,
                       pfd_admissible=int(pfd.sum()), rams_admissible=int(rams.sum()),
                       profiles_with_q=int(prof.sum()), capacity_admissible=int(capped.sum()),
                       admitted=int(feasible[a].sum()), competitive=int(competitive.sum()),
                       min_pfd=float(worst[a][:, :, SM['pfd']].min()))
            if feasible[a].any():
                idx = s.pick(feasible[a], costs[a])
                row.update(min_cost=costs[a]['W'][idx], cost_ratio=costs[a]['W'][idx]/W0,
                           seq_cost=costs[a]['W'][seq], seq_premium=costs[a]['W'][seq]/W0-1)
                comp.append(dict(target=p, rule="least_cost_this_vote",
                                 **describe(a, idx, D, O, nom, worst, costs, p),
                                 seq_premium_this_vote=costs[a]['W'][seq]/costs[a]['W'][idx]-1))
            rows.append(row)
        if not dec:
            continue
        # Alternative owner objectives within 10% of least cost.
        lim = {a: f & (costs[a]['W'] <= 1.1*W0+1e-7) for a, f in feasible.items() if f.any()}
        best = {}
        for a, f in lim.items():
            if not f.any():
                continue
            ix = np.argwhere(f)
            for idx in map(tuple, ix):
                pass
            c = costs[a]
            spread = np.where(f, c['spread'], np.inf)
            j = np.unravel_index(np.argmin(spread), f.shape)
            cand = best.get("min_spread")
            if cand is None or spread[j] < cand[0]:
                best["min_spread"] = (spread[j], a, j)
            for key, name in (("min_sum", 'bsum'), ("min_peak", 'peak')):
                v = np.where(f, c[name], np.inf)
                j = np.unravel_index(np.argmin(v), f.shape)
                if best.get(key) is None or v[j] < best[key][0]:
                    best[key] = (v[j], a, j)
            mm = np.full(f.shape, -np.inf)
            pfdm = 1-worst[a][:, :, SM['pfd']]/ceiling
            strm = 1-worst[a][:, :, SM['str']]/s.REF['strmax']
            avm = (worst[a][:, :, SM['availability']]-s.REF['avail'])/(1-s.REF['avail'])
            chm = (worst[a][:, :, SM['channel_R1y']]-s.REF['chR'])/(1-s.REF['chR'])
            minimum = np.minimum.reduce([pfdm, strm, avm, chm])[:, :, None]
            mm = np.where(f, np.broadcast_to(minimum, f.shape), -np.inf)
            j = np.unravel_index(np.argmax(mm), f.shape)
            if best.get("max_min_margin") is None or mm[j] > best["max_min_margin"][0]:
                best["max_min_margin"] = (mm[j], a, j)
        a0, x0 = dec["least"]
        alt.append(dict(target=p, rule="least_cost", **describe(a0, x0, D, O, nom, worst, costs, p)))
        for key, (_, a, j) in best.items():
            alt.append(dict(target=p, rule=key, **describe(a, j, D, O, nom, worst, costs, p)))
    return pd.DataFrame(rows), pd.DataFrame(comp), pd.DataFrame(alt)


# --------------------------------------------------------------------------
# 2. Margins of the worked 2oo3 decisions and counterfactual decomposition
# --------------------------------------------------------------------------
def worked(D, O, votes, nom, worst, costs, gates, lco):
    p = 1e-3
    a = (2, 3, 0, 0)
    dec = pd.read_csv(DATA/"decisions.csv")
    dec = dec[np.isclose(dec.target, p) & dec.architecture.eq("2oo3")]
    picks = {k: tuple(int(x) for x in dec[dec.kind.eq(k)][["D_id", "O_id", "Q_id"]].iloc[0])
             for k in ("cheapest_global", "sequential", "binding_cap")}
    mg = []
    for k, idx in picks.items():
        mg.append(dict(kind=k, **describe(a, idx, D, O, nom, worst, costs, p)))
    central, strategic = picks["cheapest_global"], picks["sequential"]
    dc_, oc, qc = central
    ds, os_, qs = strategic

    def find(lam, dc, mit, mod):
        return int(np.flatnonzero((D[:, 0] == lam) & (D[:, 1] == dc) & (D[:, 2] == mit) & (D[:, 3] == mod))[0])

    lc, dcc, mc, modc = D[dc_]
    ls, dcs, ms, mods = D[ds]
    # Rate and diagnostics change; CCF control and modularity follow the hardware rate.
    cases = {"A reference": (find(lc, dcc, mc, modc), oc),
             "B hardware rate": (find(ls, dcc, mc, modc), oc),
             "C diagnostics": (find(lc, dcs, mc, modc), oc),
             "D test and repair policy": (find(lc, dcc, mc, modc), os_),
             "E hardware rate and diagnostics": (find(ls, dcs, ms, mods), oc),
             "F design-first profile": (ds, os_)}
    ceiling = .9*p
    rows = []
    for name, (d, o) in cases.items():
        q = qs if name.startswith("F") else qc
        idx = (d, o, q)
        r = describe(a, idx, D, O, nom, worst, costs, p)
        r.update(case=name, pfd_pass=bool(worst[a][d, o, SM['pfd']] <= ceiling),
                 rams_pass=bool(rams_gate(a, worst, lco, O)[d, o]),
                 capacity_pass=bool(costs[a]['adm'][idx]), admitted=bool(gates[a][idx] and worst[a][d, o, SM['pfd']] <= ceiling))
        rows.append(r)
    return pd.DataFrame(mg), pd.DataFrame(rows)


def tradeoff(D, O, worst):
    """Screened 2oo3 PFD against base rate for three partial-test intervals."""
    a = (2, 3, 0, 0)
    rows = []
    for d in range(len(D)):
        lam, dc, mit, mod = D[d]
        if mit or mod:
            continue
        for o in range(len(O)):
            L, ts, tp, enh, fast, stock, on = O[o]
            if not (fast and enh and on and not stock and L == 2 and ts == tp):
                continue
            rows.append(dict(lambda_class=lam, DC=dc, partial_months=tp, full_years=L,
                             pfd=worst[a][d, o, SM['pfd']]))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# 3. Qualification activity
# --------------------------------------------------------------------------
def qualification(D, O, votes, nom, worst, lco):
    """Reduce qualification capacity and raise its workload; test whether the
    position of qualification in the decision order changes the outcome."""
    rows = []
    for qcap in np.round(np.arange(1.0, .39, -.04), 2):
        for audit in (1., 1.25, 1.5, 1.75, 2., 2.25):
            costs, gates = economics(D, O, votes, nom, worst, lco,
                                     cap=(1., 1., qcap), hours=(1., 1., qcap), review=qcap, audit=audit)
            for p in (1e-2, 1e-3, 1e-4, 1e-5):
                f = {a: gates[a] & (worst[a][:, :, SM['pfd'], None] <= .9*p) for a in votes}
                dec = decisions(f, costs)
                if dec is None:
                    rows.append(dict(qcap=qcap, audit=audit, target=p, feasible=False))
                    continue
                prem = {k: v[0]/dec["W0"]-1 for k, v in dec["orders"].items()}
                dfirst = [prem[k] for k in prem if k.index("D") < k.index("O")]
                ofirst = [prem[k] for k in prem if k.index("O") < k.index("D")]
                workflow = {v[3][2] for v in dec["orders"].values()}
                rows.append(dict(qcap=qcap, audit=audit, target=p, feasible=True, W0=dec["W0"],
                                 **{"prem_"+k: v for k, v in prem.items()},
                                 D_first_range=max(dfirst)-min(dfirst), O_first_range=max(ofirst)-min(ofirst),
                                 workflow_varies=len(workflow) > 1,
                                 max_BQ=max(costs[v[2]]["B"][v[3]][2] for v in dec["orders"].values()),
                                 least_BQ=costs[dec["least"][0]]["B"][dec["least"][1]][2]))
    return pd.DataFrame(rows)


def structure(D, O, votes, nom, worst, lco):
    """Reserve on the PFD allocation, service life and discount rate."""
    cases = [("reference", .10, 30, .04), ("no reserve", 0., 30, .04), ("20% reserve", .20, 30, .04),
             ("30% reserve", .30, 30, .04), ("20-year life", .10, 20, .04), ("40-year life", .10, 40, .04),
             ("undiscounted", .10, 30, 0.), ("8% discount", .10, 30, .08)]
    rows = []
    for label, reserve, life, rate in cases:
        costs, gates = economics(D, O, votes, nom, worst, lco, H=life, discount=rate)
        for p in (1e-3, 1e-4, 1e-5):
            f = {a: gates[a] & (worst[a][:, :, SM['pfd'], None] <= (1-reserve)*p) for a in votes}
            dec = decisions(f, costs)
            if dec is None:
                rows.append(dict(case=label, reserve=reserve, life=life, discount=rate, target=p, feasible=False))
                continue
            a0, x0 = dec["least"]
            fa, fx = dec["orders"]["DOQ"][2:]
            b, y = dec["binding"]
            prem = {k: v[0]/dec["W0"]-1 for k, v in dec["orders"].items()}
            rows.append(dict(case=label, reserve=reserve, life=life, discount=rate, target=p, feasible=True,
                             admitted=int(sum(v.sum() for v in f.values())), W0=dec["W0"],
                             least_vote=pm.name(a0), least_lambda=D[x0[0], 0], least_partial=O[x0[1], 2],
                             DOQ_vote=pm.name(fa), DOQ_premium=prem["DOQ"], DOQ_lambda=D[fx[0], 0],
                             DOQ_partial=O[fx[1], 2],
                             O_first_premium=min(v for k, v in prem.items() if k.index("O") < k.index("D")),
                             binding_vote=pm.name(b), binding_premium=costs[b]["W"][y]/dec["W0"]-1))
    return pd.DataFrame(rows)


def toy():
    """Two-hardware, two-interval example of Section 2 with the 2oo3 static vote."""
    rows = []
    for hw, eta, cost_d in (("d_L", 5e-6, 2), ("d_H", 1e-6, 5)):
        for op, months, cost_o in (("o_S", 6, 7), ("o_L", 24, 2)):
            T = months*pm.Y/12
            exact = static_vote_average(2, 3, eta, T)
            rows.append(dict(hardware=hw, eta=eta, operations=op, interval_months=months,
                             leading=(eta*T)**2, exact=exact, admissible=bool(exact <= 1e-3),
                             design_cost=cost_d, operations_cost=cost_o, qualification_cost=2,
                             total=cost_d+cost_o+2, T_max_months=np.sqrt(1e-3)/eta/pm.Y*12))
    return pd.DataFrame(rows)


def central_tradeoff(D, O, votes, worst, costs, gates, p=1e-3, span=1.25):
    """Admitted profiles within span*W0: cost, burdens and dependability margins,
    with the weak burden-Pareto set (peak, summed burden, cost)."""
    ceiling = .9*p
    f = {a: gates[a] & (worst[a][:, :, SM['pfd'], None] <= ceiling) for a in votes}
    dec = decisions(f, costs)
    W0 = dec["W0"]
    rows = []
    for a, m in f.items():
        c = costs[a]
        for d, o, q in np.argwhere(m & (c['W'] <= span*W0)):
            w = worst[a][d, o]
            mg = margins(a, d, o, worst, ceiling)
            rows.append(dict(architecture=pm.name(a), d=d, o=o, q=q, cost=c['W'][d, o, q],
                             premium=c['W'][d, o, q]/W0-1, peak=c['peak'][d, o, q], bsum=c['bsum'][d, o, q],
                             B_D=c['B'][d, o, q][0], B_O=c['B'][d, o, q][1], B_Q=c['B'][d, o, q][2],
                             pfd=w[SM['pfd']], str=w[SM['str']], channel_R1y=w[SM['channel_R1y']],
                             lambda_class=D[d, 0], DC=D[d, 1], partial_months=O[o, 2], full_years=O[o, 0],
                             min_margin=min(mg['m_pfd'], mg['m_str'], mg['m_availability'], mg['m_channel_R1y']),
                             **mg))
    df = pd.DataFrame(rows).sort_values("cost").reset_index(drop=True)
    best = np.inf
    front = []
    for pk in df.peak:
        front.append(pk < best-1e-12)
        best = min(best, pk)
    df["cost_peak_front"] = front
    return df


def designfirst_schedules(D, O, worst, costs, gates, p=1e-3):
    """Operations actions admitted under the design-first 2oo3 hardware at p."""
    a = (2, 3, 0, 0)
    dec = pd.read_csv(DATA/"decisions.csv")
    r = dec[np.isclose(dec.target, p) & dec.architecture.eq("2oo3") & dec.kind.eq("sequential")].iloc[0]
    d = int(r.D_id)
    rows = []
    for o in range(len(O)):
        for q in (0, 1):
            if gates[a][d, o, q] and worst[a][d, o, SM['pfd']] <= .9*p:
                L, ts, tp, enh, fast, stock, on = O[o]
                rows.append(dict(O_id=o, Q_id=q, full_years=L, surveillance_months=ts, partial_months=tp,
                                 enhanced=int(enh), fast_repair=int(fast), stock=int(stock), online=int(on),
                                 pfd=worst[a][d, o, SM['pfd']], B_O=costs[a]['B'][d, o, q][1],
                                 cost=costs[a]['W'][d, o, q], chosen=bool(o == int(r.O_id) and q == int(r.Q_id))))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# 4. Analytical and published benchmarks
# --------------------------------------------------------------------------
def static_vote_average(k, n, u, T, points=4000):
    """Exact average probability that n-k+1 or more of n channels are failed,
    for independent exponential latent failures renewed perfectly every T."""
    t = (np.arange(points)+.5)*T/points
    q = -np.expm1(-u*t)
    need = n-k+1
    pf = sum(comb(n, j)*q**j*(1-q)**(n-j) for j in range(need, n+1))
    return pf.mean()


def iec_2oo3(lDU, lDD, beta, betaD, T1, MTTR, MRT):
    lD = lDU+lDD
    tCE = lDU/lD*(T1/2+MRT)+lDD/lD*MTTR
    tGE = lDU/lD*(T1/3+MRT)+lDD/lD*MTTR
    return (6*((1-betaD)*lDD+(1-beta)*lDU)**2*tCE*tGE + betaD*lDD*MTTR + beta*lDU*(T1/2+MRT))


def iec_1oo2(lDU, lDD, beta, betaD, T1, MTTR, MRT):
    lD = lDU+lDD
    tCE = lDU/lD*(T1/2+MRT)+lDD/lD*MTTR
    tGE = lDU/lD*(T1/3+MRT)+lDD/lD*MTTR
    return (2*((1-betaD)*lDD+(1-beta)*lDU)**2*tCE*tGE + betaD*lDD*MTTR + beta*lDU*(T1/2+MRT))


def benchmarks():
    """Model runs on reduced settings against closed forms."""
    rows = []
    votes = {(1, 2, 0, 0): iec_1oo2, (2, 3, 0, 0): iec_2oo3}
    for lam in (1e-6, 3e-6, 1e-5):
        for L in (1, 2):
            dc = .6
            D = np.array([[lam, dc, 0., 0.]])
            # One full test per L years, no partial test (ts=tp=12L): ideal renewal.
            O = np.array([[L, 12*L, 12*L, 0, 1, 0, 0]], float)
            T = L*pm.Y
            for label, sc, qf, he in (("independent, perfect test", ('b', 1., 0., 0, 1.), 1., 0.),
                                      ("with CCF, imperfect test", ('nominal', 1., 1., 0, 1.), .99, 1e-4)):
                out = pm.physics_group(D, O, list(votes), sc, qfull=qf, human_error=he)
                for a, f in votes.items():
                    z = out[a][0, 0]
                    ld, ls, beta, dc_c, R, U, CU, CR, tau, qs, qp, alarm = pm.params(D, O[0], 1, sc)
                    u = float(U[0])
                    exact = static_vote_average(a[0], a[1], u, T)
                    leading = comb(a[1], a[1]-a[0]+1)*(u*T)**(a[1]-a[0]+1)/(a[1]-a[0]+2)
                    lDU = float(ld[0]*(1-dc))
                    lDD = float(ld[0]*dc)
                    iec = f(lDU, lDD, float(beta[0]), float(beta[0])/2, T, float(tau), float(tau))
                    rows.append(dict(case=label, architecture=pm.name(a), lambda_class=lam,
                                     full_years=L, u_independent=u, model_pfd_ind=z[pm.MI['pfd_ind']],
                                     model_pfd=z[pm.MI['pfd']], exact_static=exact, leading=leading,
                                     iec_61508_6=iec, beta=float(beta[0]), mttr=float(tau)))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# 5. Joint sensitivity
# --------------------------------------------------------------------------
FACTORS = [  # name, low, high, log scale
    ("rate", .5, 2., True), ("ccf", .5, 2., True), ("qfull", .98, .995, False),
    ("human_error", 3e-5, 3e-4, True), ("repair", .75, 1.5, False),
    ("relcost", .75, 1.25, False), ("feature", .75, 1.25, False), ("test", .75, 1.25, False),
    ("trip", .5, 2., True), ("audit", .75, 1.25, False), ("obs", .75, 1.25, False),
    ("capacity", .85, 1.15, False),
]


def joint(samples=64, seed=20261210, start=0, stop=None):
    unit = qmc.Sobol(len(FACTORS), scramble=True, seed=seed).random(samples)
    rows = []
    for i in range(start, stop or samples):
        x = {}
        for (name, lo, hi, lg), u in zip(FACTORS, unit[i]):
            x[name] = float(np.exp(np.log(lo)+u*(np.log(hi)-np.log(lo))) if lg else lo+u*(hi-lo))
        D, O, votes, nom, worst, lco = physics(x["rate"], x["ccf"], x["qfull"], x["human_error"], x["repair"])
        cap = (x["capacity"],)*3
        costs, gates = economics(D, O, votes, nom, worst, lco, cap=cap, hours=cap, review=x["capacity"],
                                 relcost=x["relcost"], feature=x["feature"], test=x["test"],
                                 trip=x["trip"], audit=x["audit"], obs=x["obs"])
        for p in (1e-3, 1e-4, 1e-5):
            f = {a: gates[a] & (worst[a][:, :, SM['pfd'], None] <= .9*p) for a in votes}
            dec = decisions(f, costs)
            row = dict(sample=i, target=p, **x, admitted=int(sum(v.sum() for v in f.values())))
            if dec:
                a0, x0 = dec["least"]
                prem = {k: v[0]/dec["W0"]-1 for k, v in dec["orders"].items()}
                best = min(prem, key=prem.get)
                b, y = dec["binding"]
                fa, fidx = dec["orders"]["DOQ"][2:]
                row.update(W0=dec["W0"], least_vote=pm.name(a0), DOQ_vote=pm.name(fa),
                           DOQ_premium=prem["DOQ"], best_order=best, best_premium=prem[best],
                           O_first_min=min(v for k, v in prem.items() if k.index("O") < k.index("D")),
                           D_first_min=min(v for k, v in prem.items() if k.index("D") < k.index("O")),
                           binding_vote=pm.name(b), binding_premium=costs[b]["W"][y]/dec["W0"]-1,
                           least_peak=costs[a0]["peak"][x0], DOQ_peak=costs[fa]["peak"][fidx],
                           least_lambda=D[x0[0], 0], DOQ_lambda=D[fidx[0], 0],
                           least_partial=O[x0[1], 2], DOQ_partial=O[fidx[1], 2],
                           least_pfd=worst[a0][x0[0], x0[1], SM['pfd']],
                           DOQ_pfd=worst[fa][fidx[0], fidx[1], SM['pfd']],
                           least_str=worst[a0][x0[0], x0[1], SM['str']],
                           DOQ_str=worst[fa][fidx[0], fidx[1], SM['str']])
            rows.append(row)
        print(f"joint sample {i+1}/{samples}", flush=True)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--joint", type=int, default=0, help="Joint-sensitivity sample size (0 skips).")
    options = parser.parse_args()
    D, O, votes, nom, worst, lco = physics()
    costs, gates = economics(D, O, votes, nom, worst, lco)
    f, comp, alt = funnel(D, O, votes, nom, worst, lco, costs, gates)
    f.to_csv(DATA/"architecture_funnel.csv", index=False)
    comp.to_csv(DATA/"architecture_competitors.csv", index=False)
    alt.to_csv(DATA/"alternative_objectives.csv", index=False)
    mg, cf = worked(D, O, votes, nom, worst, costs, gates, lco)
    mg.to_csv(DATA/"rams_margins.csv", index=False)
    cf.to_csv(DATA/"counterfactual.csv", index=False)
    tradeoff(D, O, worst).to_csv(DATA/"physical_tradeoff.csv", index=False)
    qualification(D, O, votes, nom, worst, lco).to_csv(DATA/"qualification_activity.csv", index=False)
    benchmarks().to_csv(DATA/"benchmarks.csv", index=False)
    structure(D, O, votes, nom, worst, lco).to_csv(DATA/"structure_sensitivity.csv", index=False)
    toy().to_csv(DATA/"toy_case.csv", index=False)
    central_tradeoff(D, O, votes, worst, costs, gates).to_csv(DATA/"central_tradeoff.csv", index=False)
    designfirst_schedules(D, O, worst, costs, gates).to_csv(DATA/"designfirst_schedules.csv", index=False)
    if options.joint:
        joint(options.joint).to_csv(DATA/"joint_sensitivity.csv", index=False)


if __name__ == "__main__":
    main()
