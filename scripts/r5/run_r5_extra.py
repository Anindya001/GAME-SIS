"""R5 supplementary runs:
  1. bargaining and deviations against the SIL 3 operations-first outcome (both laws);
  2. complete classification of the SIL 4 Route 1H domain and admitted counts per family;
  3. test-quality corners (full-test detection, reinstatement error) for the selected profiles.
Writes r5_extra.json.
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

t0 = time.time()
menus = E.build()
D, O = menus["quadratic"][0], menus["quadratic"][1]
oracle = E.Oracle(D, O, f"{OUT}/coupled_cache.pkl")
CAP = np.asarray(E.cd.CAP, float)
out = {}


def log(*x):
    print(f"[{time.time() - t0:7.0f}s]", *x, flush=True)


# 1. SIL 3 operations-first bargaining --------------------------------------
for law in ("quadratic", "exponential"):
    r = json.load(open(f"{OUT}/r5_{law}_sil3.json"))
    d0 = r["operations_first_manuscript"]
    dom = E.Domain(menus[law], 3, 1e-4, oracle)
    a0 = [a for a in dom.fs if E.pm.name(a) == d0["arch"]][0]
    ref = dom.c[a0]["B"][(d0["D_id"], d0["O_id"], d0["Q_id"])]
    nt = [(a, int(i[0]), int(i[1])) for a, f in dom.fs.items() for i in np.argwhere(f & (dom.c[a]["B"] < ref - E.TOL).all(-1))]
    it, _ = dom.first_passing([((0,), k[0], (k[1], k[2], 0)) for k in nt]) if nt else (None, 0)
    sol, ncand, ngood = dom.bargain(ref, CAP, count_all=False)
    rec = dict(ref_B=[float(x) for x in ref], no_transfer_candidates=len(nt),
               no_transfer_admissible=it is not None, prop1_candidates=ncand, first_admissible=ngood)
    if sol:
        cc = dom.c[sol["a"]]
        i = sol["i"]
        rec.update(agreement=dict(arch=E.pm.name(sol["a"]), D_id=i[0], O_id=i[1], Q_id=i[2], cost=float(cc["W"][i]),
                                  DC=float(D[i[0], 1]), rate=float(D[i[0], 0]), modular=float(D[i[0], 3]),
                                  surveillance_m=float(O[i[1], 1]), partial_PTI_m=float(O[i[1], 2]), full_PTI_y=float(O[i[1], 0])),
                   transfers=[float(x) for x in sol["transfers"]], post_B=[float(x) for x in sol["post"]])
        dev = dom.deviations(sol, CAP)
        rec["deviations"] = {["development", "operations", "qualification"][pl]:
                             None if v[1] is None else dict(gain_pp=100 * float(v[0] - v[1][0]), to=[int(x) for x in v[1][2]],
                                                            DC=float(D[v[1][2][0], 1]), modular=float(D[v[1][2][0], 3]),
                                                            surveillance_m=float(O[v[1][2][1], 1]), partial_PTI_m=float(O[v[1][2][1], 2]),
                                                            full_PTI_y=float(O[v[1][2][1], 0]))
                             for pl, v in dev.items()}
        rec["stable"] = all(v[1] is None for v in dev.values())
    out[f"sil3_operations_first_{law}"] = rec
    log("SIL3 ops-first bargaining", law, "agreement" if sol else "none", rec.get("stable"))
    oracle.save()

# 2. complete SIL 4 classification -------------------------------------------
for law in ("quadratic", "exponential"):
    dom = E.Domain(menus[law], 4, 1e-5, oracle)
    keys = sorted({(a, int(i[0]), int(i[1])) for a, f in dom.fs.items() for i in np.argwhere(f)}, key=str)
    st = oracle.check(keys, dom.thr)
    fam = {}
    for a, f in dom.fs.items():
        ix = np.argwhere(f)
        n = sum(1 for i in ix if st[(a, int(i[0]), int(i[1]))])
        phys = len({(int(i[0]), int(i[1])) for i in ix if st[(a, int(i[0]), int(i[1]))]})
        if n:
            fam[E.pm.name(a)] = dict(profiles=n, physical=phys)
    out[f"sil4_counts_{law}"] = dict(gated_physical=len(keys), admissible_physical=sum(st.values()),
                                     admitted_profiles=sum(v["profiles"] for v in fam.values()), families=fam)
    log("SIL4", law, out[f"sil4_counts_{law}"])
    oracle.save()

# 3. test-quality corners for the selected profiles -------------------------
corners = [("nominal", .99, 1e-4), ("full detection 98%", .98, 1e-4), ("full detection 99.9%", .999, 1e-4),
           ("reinstatement 1e-5", .99, 1e-5), ("reinstatement 1e-3", .99, 1e-3)]
sel = {}
for law, sil, p in (("quadratic", 3, 1e-4), ("quadratic", 4, 1e-5)):
    r = json.load(open(f"{OUT}/r5_{law}_sil{sil}.json"))
    for rule in ("least_cost", "minimax"):
        pr = r[rule]["profile"]
        a = [x for x in menus[law][2] if E.pm.name(x) == pr["arch"]][0]
        d = (*D[pr["D_id"], :3], 0.)
        o = tuple(O[pr["O_id"]])
        vals = {}
        for name, qf, he in corners:
            w = max(E.cycle_pfd(a, d, o, j, qf, he, st, True) for j in range(9) for st in (False, True))
            vals[name] = dict(worst=w, ratio_to_ceiling=w / (.9 * p))
        sel[f"SIL{sil}_{rule}"] = dict(arch=pr["arch"], D_id=pr["D_id"], O_id=pr["O_id"], corners=vals)
        log("corners", sil, rule, {k: round(v["ratio_to_ceiling"], 3) for k, v in vals.items()})
out["test_quality_corners"] = sel
out["seconds"] = time.time() - t0
json.dump(out, open(f"{OUT}/r5_extra.json", "w"), indent=1)
oracle.save()
log("done")
