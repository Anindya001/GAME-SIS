"""Check the numbers and code claims in the GAME-SIS pivot and implementation plan
(version 2) against the collaborative-sil branch.

Usage:
    python verify_pivot_implementation.py /path/to/GAME-SIS-checkout [--lp N]

The checkout must be on branch collaborative-sil, with the generated tables in
data/ (run scripts/collaborative_design.py, collaborative_coupled.py and
collaborative_shortlist.py first). --lp N sets the number of random instances
used to test Proposition 1 against a linear programme (default 2000; needs scipy).

Groups:
  A. design menus and admitted counts          (plan Sec. 3)
  B. SIL 3 and SIL 4 comparison tables         (Sec. 4)
  C. capability scenarios                      (Sec. 7)
  D. agreements and coupled verdicts           (Sec. 11.1, 11.9)
  E. code conventions                          (Sec. 11.3, 11.8, Prop. 1)
  F. Proposition 1 against a linear programme  (Sec. 6.5)
Exit code 0 if every check passes, 1 otherwise.
"""
import sys
import pathlib
import numpy as np
import pandas as pd

args = sys.argv[1:]
n_lp = 2000
if "--lp" in args:
    n_lp = int(args[args.index("--lp") + 1])
    del args[args.index("--lp"):args.index("--lp") + 2]
root = pathlib.Path(args[0] if args else ".")
D = root / "data"
results = []


def check(name, got, want, tol=None):
    ok = (got == want) if tol is None else abs(got - want) <= tol * max(abs(want), 1e-300)
    results.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'}  {name}: got {got!r}, expected {want!r}")


cnt = pd.read_csv(D / "collab_counts.csv")
sl = pd.read_csv(D / "collab_shortlist.csv")
sc = pd.read_csv(D / "collab_scenarios.csv")
cp = pd.read_csv(D / "collab_coupled.csv")
ag = pd.read_csv(D / "collab_agreements.csv")
att = pd.read_csv(D / "collab_shortlist_attempts.csv")

# A. menus and counts ------------------------------------------------------
check("A reference menu size 60 x 288 x 12 x 2", 60 * 288 * 12 * 2, 414720)
check("A extended menu size 144 x 288 x 12 x 2", 144 * 288 * 12 * 2, 995328)
check("A extended / reference size", round(995328 / 414720, 2), 2.4)
want = {("reference", 3, "none"): 11028, ("reference", 3, "1H"): 7692,
        ("extended", 3, "none"): 49156, ("extended", 3, "1H"): 39404,
        ("reference", 4, "none"): 148, ("reference", 4, "1H"): 0,
        ("extended", 4, "none"): 4354, ("extended", 4, "1H"): 1772}
for (m, s, r), n in want.items():
    got = int(cnt[(cnt.menu == m) & (cnt.sil == s) & (cnt.route == r)].admitted.iloc[0])
    check(f"A admitted {m} SIL{s} route {r}", got, n)


# B. comparison tables -----------------------------------------------------
def row(sil, arch):
    return sl[(sl.sil == sil) & (sl.architecture == arch)].iloc[0]


def worst(r):
    return max(r.coupled_all_leg, r.coupled_pair_all_leg)


spec = {
    (3, "2oo3"): dict(DC=0.9, rate=1e-6, surv=12, ppti=12, fpti=5, pfd=8.269e-5, cost=38.250,
                      peak=53.10, D=45.65, O=15.86, Q=53.10, margin=8.12),
    (3, "2oo4"): dict(DC=0.6, rate=1e-6, surv=12, ppti=12, fpti=5, pfd=7.934e-5, cost=40.458,
                      peak=55.44, D=47.08, O=18.37, Q=55.44, margin=11.85),
    (4, "2oo3"): dict(DC=0.99, rate=3e-7, surv=6, ppti=6, fpti=1, pfd=7.323e-6, cost=52.023,
                      peak=68.42, D=64.06, O=22.69, Q=68.42, margin=18.64),
    (4, "2oo4"): dict(DC=0.90, rate=3e-7, surv=3, ppti=12, fpti=1, pfd=8.357e-6, cost=51.309,
                      peak=65.58, D=59.36, O=27.14, Q=65.58, margin=7.15),
}
for (sil, arch), v in spec.items():
    r = row(sil, arch)
    t = f"B SIL{sil} {arch}"
    check(f"{t} DC", float(r.DC), v["DC"])
    check(f"{t} base rate (/h)", float(r.lambda_class), v["rate"], 1e-9)
    check(f"{t} surveillance (months)", float(r.surveillance_months), float(v["surv"]))
    check(f"{t} partial PTI (months)", float(r.partial_PTI_months), float(v["ppti"]))
    check(f"{t} full PTI (years)", float(r.full_PTI_years), float(v["fpti"]))
    check(f"{t} worst coupled PFD", float(worst(r)), v["pfd"], 5e-4)
    check(f"{t} cost (kCU/yr)", round(float(r.total) / 1000, 3), v["cost"])
    check(f"{t} peak (%)", round(100 * float(r.peak), 2), v["peak"])
    check(f"{t} development (%)", round(100 * float(r.D_burden), 2), v["D"])
    check(f"{t} operations (%)", round(100 * float(r.OM_burden), 2), v["O"])
    check(f"{t} qualification (%)", round(100 * float(r.Q_burden), 2), v["Q"])
    check(f"{t} margin to 0.9p (%)", round(100 * (1 - worst(r) / (0.9 * r.target)), 2), v["margin"])
a, b = row(4, "2oo3"), row(4, "2oo4")
check("B SIL4 cost gap (%)", round(100 * (a.total - b.total) / b.total, 2), 1.39)
check("B SIL4 qualification review hours higher for 2oo4", bool(b.Q_review_hours > a.Q_review_hours), True)

# C. capability scenarios (extended, Route 1H, SIL 4) ----------------------
s1 = sc[(sc.route == "1H") & (sc.menu == "extended") & (sc.sil == 4)].set_index("scenario")
table = [("reference", "2oo3", 1772), ("development_0.5", "none", 0), ("operations_0.5", "2oo3", 1680),
         ("qualification_0.5", "none", 0), ("qualification_0.75", "2oo3", 308),
         ("surveillance_12m", "2oo4-D", 160), ("full_2y", "2oo4", 768), ("full_5y", "2oo4-D", 256),
         ("dc_80", "none", 0), ("dc_95", "2oo4", 1332), ("rate_floor_1e-6", "2oo4-D", 176),
         ("no_diversity", "2oo3", 864)]
for scen, vote, n in table:
    check(f"C {scen} vote", s1.loc[scen, "architecture"], vote)
    check(f"C {scen} admitted", int(s1.loc[scen, "admitted"]), n)
ref3 = sc[(sc.route == "1H") & (sc.menu == "reference") & (sc.sil == 3)].set_index("scenario")
check("C reference-menu SIL3 at qualification 50% (not new to the extension)",
      int(ref3.loc["qualification_0.5", "admitted"]), 0)

# D. agreements and coupled verdicts ----------------------------------------
e4 = ag[(ag.menu == "extended") & (ag.route == "1H") & (ag.sil == 4)]
check("D SIL4 agreement uses one profile for every disagreement",
      e4[["D_id", "O_id", "Q_id"]].drop_duplicates().shape[0], 1)
lc = att[(att.sil == 4) & (att.architecture == "2oo3")].sort_values("cost").iloc[0]
check("D SIL4 agreement profile equals the least-cost 2oo3 profile",
      (int(e4.D_id.iloc[0]), int(e4.O_id.iloc[0])), (int(lc.D_id), int(lc.O_id)))
check("D that profile fails the coupled check", bool(lc.passes), False)
pv = cp[cp.variant == "pair_and_all_leg"].set_index(["sil", "rule"])
for rule in ("least_cost", "design_first", "operations_first"):
    check(f"D SIL4 {rule} fails the coupled check", bool(pv.loc[(4, rule), "passes"]), False)
check("D SIL4 least-cost coupled/additive ratio", round(float(pv.loc[(4, "least_cost"), "ratio"]), 3), 1.139)
e3 = ag[(ag.menu == "extended") & (ag.route == "1H") & (ag.sil == 3) & (ag.captype == "unrestricted")].set_index("disagreement")
check("D SIL3: no agreement against design-first", e3.loc["design_first", "architecture"], "none")
check("D SIL3: no agreement against operations-first", e3.loc["operations_first", "architecture"], "none")
check("D SIL3: agreement against the adverse GNE", e3.loc["adverse_GNE", "architecture"], "2oo3")
check("D SIL3: profiles with strict gains after transfers (adverse GNE)",
      int(e3.loc["adverse_GNE", "strict_transfer"]), 54)
check("D SIL3: transfers sum to zero (adverse GNE)",
      abs(float(e3.loc["adverse_GNE", ["transfer_D", "transfer_O", "transfer_Q"]].sum())) < 1e-6, True)

# E. code conventions -------------------------------------------------------
src = (root / "scripts" / "collaborative_design.py").read_text()
solve = (root / "model" / "decision" / "solve.py").read_text()
check("E delegated owner ranks by cost, then peak",
      "choices.append((c[a]['W'][i],c[a]['peak'][i],a,i))" in src, True)
check("E capability scenarios scale money and hours together",
      "cap=CAP*np.asarray(scale);hours=HOURS*np.asarray(scale)" in src, True)
check("E agreement test is Proposition 1 (floors below disagreement, money slack positive)",
      "strict=(head>TOL).all(1)&(slack>TOL)" in src, True)
check("E central least cost ranks by cost, then peak, then total burden",
      "keys=['peak','bsum','W'] if kind=='peak' else ['W','peak','bsum']" in solve, True)
for f in ("model/dependability/physical_model.py", "model/dependability/coupled.py",
          "model/decision/solve.py", "scripts/threshold.py", "scripts/game_checks.py",
          "scripts/make_ress_figures.py", "verification/verify_collaborative.py"):
    check(f"E file exists: {f}", (root / f).is_file(), True)

# F. Proposition 1 against a linear programme -------------------------------
try:
    from scipy.optimize import linprog
    rng = np.random.default_rng(7)
    agree = 0
    for _ in range(n_lp):
        C = rng.uniform(0.5, 3, 3)
        b = rng.uniform(0.05, 1, 3)
        f = b * rng.uniform(0.3, 1.3, 3)
        W = rng.uniform(0, 1.3) * float(np.sum(C * b))
        res = linprog(np.r_[np.zeros(3), -1.0],
                      A_ub=np.r_[np.c_[np.diag(1 / C), np.ones(3)], np.c_[np.zeros((3, 3)), np.ones(3)]],
                      b_ub=np.r_[b, b - f], A_eq=np.r_[np.ones(3), 0][None], b_eq=[W],
                      bounds=[(0, None)] * 3 + [(None, None)], method="highs")
        lp = res.status == 0 and -res.fun > 1e-12
        prop = bool(np.all(f < b - 1e-12) and W < np.sum(C * b) - 1e-12)
        agree += lp == prop
    check(f"F Proposition 1 agrees with the LP on {n_lp} random instances", agree, n_lp)
except ImportError:
    print("SKIP  F scipy not installed")

print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
