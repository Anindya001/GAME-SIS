"""Run the R5 completion study case by case and write results/r5_<law>_sil<k>.json.

Usage: python run_r5.py LAW SIL      (LAW: quadratic | exponential; SIL: 3 | 4)
"""
import json
import sys
import time

import numpy as np

import pathlib as _pl
HERE = _pl.Path(__file__).resolve().parent
OUT = HERE.parents[1] / "results" / "r5"
sys.path.insert(0, str(HERE))
import engine as E  # noqa: E402

law, sil = sys.argv[1], int(sys.argv[2])
p = {3: 1e-4, 4: 1e-5}[sil]
t0 = time.time()
menus = E.build()
data = menus[law]
D, O = data[0], data[1]
oracle = E.Oracle(D, O, f"{OUT}/coupled_cache.pkl")
dom = E.Domain(data, sil, p, oracle)
CAP = np.asarray(E.cd.CAP, float)


def prof(a, i):
    if a is None:
        return None
    cc = dom.c[a]
    i = tuple(int(x) for x in i)
    rec = dict(arch=E.pm.name(a), D_id=i[0], O_id=i[1], Q_id=i[2],
               rate=float(D[i[0], 0]), DC=float(D[i[0], 1]), CCF=float(D[i[0], 2]), modularity=float(D[i[0], 3]),
               full_PTI_y=float(O[i[1], 0]), surveillance_m=float(O[i[1], 1]), partial_PTI_m=float(O[i[1], 2]),
               workflow="automated" if i[2] else "manual",
               cost=float(cc["W"][i]), peak=float(cc["peak"][i]), bsum=float(cc["bsum"][i]),
               B=[float(x) for x in cc["B"][i]], money=[float(x) for x in cc["vals"][i]],
               hours=[float(x) for x in cc["hrs"][i]], review_h=float(cc["review"][i]),
               floor=[float(x) for x in cc["floor"][i]])
    key = (a, i[0], i[1])
    if key in oracle.cache and len(oracle.cache[key]) == len(E.ORDER):
        wst, pair, allleg = oracle.worst(key)
        rec.update(worst_coupled=wst, pair_and_all_leg=pair, all_leg=allleg, margin=1 - wst / (.9 * p))
    return rec


def log(*x):
    print(f"[{time.time() - t0:7.0f}s] {law} SIL{sil}:", *x, flush=True)


out = dict(law=law, sil=sil, p=p, gated_profiles=int(sum(f.sum() for f in dom.fs.values())),
           gated_physical=int(sum(len({(i[0], i[1]) for i in np.argwhere(f)}) for f in dom.fs.values())))
log("gated profiles", out["gated_profiles"], "physical", out["gated_physical"])

it, n = dom.least_cost()
out["least_cost"] = dict(profile=prof(it[1], it[2]) if it else None, ranked_checked=n)
log("least cost", out["least_cost"]["profile"] and (out["least_cost"]["profile"]["arch"], round(out["least_cost"]["profile"]["cost"], 2)), "checked", n)
oracle.save()
if it is None:
    json.dump(out, open(f"{OUT}/r5_{law}_sil{sil}.json", "w"), indent=1)
    sys.exit()
w0 = dom.c[it[1]]["W"][it[2]]
it2, n2 = dom.minimax(w0)
out["minimax"] = dict(profile=prof(it2[1], it2[2]) if it2 else None, ranked_checked=n2)
log("minimax", out["minimax"]["profile"] and (out["minimax"]["profile"]["arch"], round(out["minimax"]["profile"]["peak"], 4)), "checked", n2)
oracle.save()

# least-cost profile of every architecture family
fam = {}
for a in (dom.fs if sil == 4 else []):
    sub = {a: dom.fs[a]}
    saved = dom.fs
    dom.fs = sub
    itA, nA = dom.least_cost()
    dom.fs = saved
    fam[E.pm.name(a)] = dict(profile=prof(itA[1], itA[2]) if itA else None, ranked_checked=nA)
    log("family", E.pm.name(a), itA and round(float(dom.c[a]["W"][itA[2]]), 2), "checked", nA)
    oracle.save()
out["families"] = fam

import signal


class Late(Exception):
    pass


def _late(*_):
    raise Late()


signal.signal(signal.SIGALRM, _late)
SEQ = [("design_first", (0, 1, 2))] + ([("operations_first", (1, 0, 2))] if sil == 4 else [])
for name, order in SEQ:
    for owner in ("manuscript", "cost_first"):
        z = dom.sequential(order, owner)
        out[f"{name}_{owner}"] = prof(*z) if z else None
        log(name, owner, z and (E.pm.name(z[0]), round(float(dom.c[z[0]]["W"][z[1]]), 2)))
        oracle.save()

for name in ("design_first_manuscript", "operations_first_manuscript", "design_first_cost_first"):
    if name not in out:
        continue
    d0 = out.get(name)
    if d0 is None:
        continue
    a0 = [a for a in dom.fs if E.pm.name(a) == d0["arch"]][0]
    ref = dom.c[a0]["B"][(d0["D_id"], d0["O_id"], d0["Q_id"])]
    # strict improvement without transfers
    nt = []
    for a, f in dom.fs.items():
        for i in np.argwhere(f & (dom.c[a]["B"] < ref - E.TOL).all(-1)):
            nt.append((a, int(i[0]), int(i[1])))
    if sil == 4:
        st = oracle.check(nt, dom.thr) if nt else {}
        n_nt = sum(1 for k in nt if st[k])
    else:                                       # existence only
        items = [((0,), k[0], (k[1], k[2], 0)) for k in nt]
        it, _ = dom.first_passing(items) if items else (None, 0)
        n_nt = f"{len(nt)} gated candidates; " + ("none admissible" if it is None else "at least one admissible")
    sol, ncand, ngood = dom.bargain(ref, CAP, count_all=(sil == 4))
    rec = dict(disagreement=name, ref_B=[float(x) for x in ref], strict_without_transfers=n_nt,
               prop1_candidates=ncand, strict_with_transfers_admissible=ngood)
    if sol:
        rec.update(agreement=prof(sol["a"], sol["i"]), nash=float(sol["nash"]),
                   transfers=[float(x) for x in sol["transfers"]], post_B=[float(x) for x in sol["post"]])
        dev = dom.deviations(sol, CAP)
        rec["deviations"] = {["development", "operations", "qualification"][pl]:
                             dict(post=float(v[0]), improving_options=v[2],
                                  best=None if v[1] is None else dict(burden=float(v[1][0]), gain_pp=100 * float(v[0] - v[1][0]),
                                                                      profile=prof(sol["a"], v[1][2])))
                             for pl, v in dev.items()}
        rec["stable"] = all(v[1] is None for v in dev.values())
    out[f"bargain_{name}"] = rec
    log("bargain vs", name, "candidates", ncand, "admissible", ngood, "stable", rec.get("stable"))
    oracle.save()

if sil == 3:
    signal.alarm(2400)
    try:
        z = dom.sequential((1, 0, 2), "manuscript")
        out["operations_first_manuscript"] = prof(*z) if z else None
        log("operations_first manuscript", z and (E.pm.name(z[0]), round(float(dom.c[z[0]]["W"][z[1]]), 2)))
    except Late:
        out["operations_first_manuscript"] = "not completed within 40 min"
        log("operations_first not completed within 40 min")
    signal.alarm(0)
out["coupled_evaluations_cached"] = int(sum(len(v) for v in oracle.cache.values()))
out["seconds"] = time.time() - t0
json.dump(out, open(f"{OUT}/r5_{law}_sil{sil}.json", "w"), indent=1)
oracle.save()
log("done")
