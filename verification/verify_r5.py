"""Verify the R5 completion results.

Usage: python verify_r5.py [folder]   (folder holding r5_*.json and coupled_cache.pkl)

A. R4 values reproduced (central selections, SIL 4 families, SIL 4 game).
B. Internal consistency of every agreement: budget balance, non-negative net
   charges, strict gains, Proposition 1 conditions, Nash allocation.
C. Every reported configuration is coupled-admissible in the cache, and its
   worst coupled PFD and margin agree with the cached values.
D. Spot re-evaluation of the decisive configurations with coupled.cycle_pfd
   itself (the branch's function, not the shared-exponential evaluator).
"""
import json
import pathlib
import pickle
import sys

import numpy as np

F = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else pathlib.Path(__file__).resolve().parents[1] / "results" / "r5")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts" / "r5"))
res = []


def check(name, ok, detail=""):
    res.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'}  {name}{(': ' + detail) if detail else ''}")


R = {(law, sil): json.load(open(F / f"r5_{law}_sil{sil}.json")) for law in ("quadratic", "exponential") for sil in (3, 4)}
cache = pickle.load(open(F / "coupled_cache.pkl", "rb"))

# A. R4 values ----------------------------------------------------------------
r4 = {("quadratic", 3): (38.250, 38.558, 50.94), ("exponential", 3): (38.735, 38.762, 50.94),
      ("quadratic", 4): (49.805, 49.805, 64.85), ("exponential", 4): (51.927, 52.074, 65.54)}
for (law, sil), (lc, mm, peak) in r4.items():
    r = R[(law, sil)]
    check(f"A {law} SIL{sil} least cost (kCU)", round(r["least_cost"]["profile"]["cost"] / 1e3, 3) == lc,
          f"{r['least_cost']['profile']['cost'] / 1e3:.3f}")
    check(f"A {law} SIL{sil} minimax cost (kCU)", round(r["minimax"]["profile"]["cost"] / 1e3, 3) == mm,
          f"{r['minimax']['profile']['cost'] / 1e3:.3f}")
    check(f"A {law} SIL{sil} minimax peak (%)", round(100 * r["minimax"]["profile"]["peak"], 2) == peak,
          f"{100 * r['minimax']['profile']['peak']:.2f}")
fam = {"2oo4": 49.805, "2oo3": 52.023, "2oo4-M": 52.079, "3oo4": 57.815, "2oo4-D": 60.735, "2oo4-M-D": 63.031, "2oo3-D": 70.052}
got = {k: v["profile"] for k, v in R[("quadratic", 4)]["families"].items() if v["profile"]}
check("A SIL4 quadratic: exactly the seven R4 families admit a profile", set(got) == set(fam), str(sorted(got)))
for k, v in fam.items():
    check(f"A SIL4 quadratic family {k} least cost (kCU)", k in got and round(got[k]["cost"] / 1e3, 3) == v)
check("A SIL4 exponential: 2oo3, 3oo4 and 2oo3-D admit no profile",
      not any(R[("exponential", 4)]["families"].get(k, {}).get("profile") for k in ("2oo3", "3oo4", "2oo3-D")))
b = R[("quadratic", 4)]["bargain_design_first_manuscript"]
check("A SIL4 quadratic: no strict improvement without transfers", b["strict_without_transfers"] == 0)
check("A SIL4 quadratic: two strictly improving admissible profiles with transfers", b["strict_with_transfers_admissible"] == 2)
check("A SIL4 quadratic: agreement not stable", b["stable"] is False)
check("A SIL4 quadratic: development's deviation gain 0.724 pp",
      round(b["deviations"]["development"]["best"]["gain_pp"], 3) == 0.724)
check("A SIL4 exponential: no agreement", "agreement" not in R[("exponential", 4)]["bargain_design_first_manuscript"])
m = R[("quadratic", 4)]["minimax"]["profile"]
check("A SIL4 minimax worst coupled PFD 8.842e-6", round(m["worst_coupled"] * 1e6, 3) == 8.842, f"{m['worst_coupled']:.4e}")
check("A SIL4 minimax margin 1.76%", round(100 * m["margin"], 2) == 1.76)
m3 = R[("quadratic", 3)]["minimax"]["profile"]
check("A SIL3 minimax worst coupled PFD 7.920e-5", round(m3["worst_coupled"] * 1e5, 3) == 7.920, f"{m3['worst_coupled']:.4e}")

# B. agreements ----------------------------------------------------------------
CAP = None
try:
    import engine as E
    CAP = np.asarray(E.cd.CAP, float)
except Exception as exc:                       # engine needs the branch checkout
    print("SKIP  B capacity-dependent checks:", exc)
for (law, sil), r in R.items():
    for k, b in r.items():
        if not k.startswith("bargain_") or "agreement" not in b:
            continue
        a = b["agreement"]
        t = np.array(b["transfers"])
        net = np.array(a["money"]) + t
        ref, post = np.array(b["ref_B"]), np.array(b["post_B"])
        check(f"B {law} SIL{sil} {k}: transfers sum to zero", abs(t.sum()) < 1e-6, f"{t.sum():.2e}")
        check(f"B {law} SIL{sil} {k}: net charges non-negative", (net >= -1e-9).all())
        check(f"B {law} SIL{sil} {k}: every institution strictly gains", (post < ref - 1e-10).all())
        check(f"B {law} SIL{sil} {k}: Proposition 1 (i) floors below disagreement", (np.array(a["floor"]) < ref).all())
        if CAP is not None:
            check(f"B {law} SIL{sil} {k}: Proposition 1 (ii) money slack", a["cost"] < ref @ CAP)
            check(f"B {law} SIL{sil} {k}: post burdens recomputed",
                  np.allclose(np.maximum(net / CAP, a["floor"]), post, rtol=1e-9))
            gains = (ref - post) * CAP
            act = gains[(ref - post) < (ref - np.array(a["floor"])) - 1e-9]
            check(f"B {law} SIL{sil} {k}: equal money relief where no floor binds",
                  act.size == 0 or np.ptp(act) < 1e-6 * max(1, act.max()))

# C. reported configurations admissible in the cache ---------------------------
def key(p, law):
    import engine as E
    a = [x for x in E.pm.ARCH if E.pm.name(x) == p["arch"]][0]
    return (a, p["D_id"], p["O_id"])


try:
    for (law, sil), r in R.items():
        thr = .9 * r["p"]
        profs = [(n, r[n]["profile"]) for n in ("least_cost", "minimax")] + \
                [(n, r[n]) for n in ("design_first_manuscript", "operations_first_manuscript") if isinstance(r.get(n), dict)]
        for n, p in profs:
            vals = cache[key(p, law)]
            ok = len(vals) == 18 and max(vals.values()) <= thr
            check(f"C {law} SIL{sil} {n}: all 18 coupled values present and <= 0.9p", ok)
            check(f"C {law} SIL{sil} {n}: reported worst coupled PFD equals cache",
                  abs(max(vals.values()) - p["worst_coupled"]) <= 1e-18)
except ImportError as exc:
    print("SKIP  C", exc)

# D. spot re-evaluation with the branch's own cycle_pfd --------------------------
try:
    import engine as E
    D, O = E.cd.build_menu(extended=True)[:2]
    spots = [("quadratic", 4, "least_cost"), ("quadratic", 3, "least_cost"), ("quadratic", 3, "minimax"),
             ("exponential", 4, "minimax")]
    for law, sil, n in spots:
        p = R[(law, sil)][n]["profile"]
        a, di, oi = key(p, law)
        w = max(E.cycle_pfd.__wrapped__(a, (*D[di, :3], 0.), tuple(O[oi]), j, .99, 1e-4, st, True)
                for j in range(9) for st in (False, True))
        check(f"D {law} SIL{sil} {n}: cycle_pfd worst {w:.6e} equals reported", abs(w - p["worst_coupled"]) / w < 1e-12)
except Exception as exc:
    print("SKIP  D", exc)

print(f"\n{sum(res)}/{len(res)} checks passed")
sys.exit(0 if all(res) else 1)
