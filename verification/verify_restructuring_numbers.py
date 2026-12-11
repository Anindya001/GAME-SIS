"""Check the numbers quoted in the GAME-SIS restructuring plan against the
collaborative-sil branch results.

Usage:
    python verify_restructuring_numbers.py /path/to/GAME-SIS-checkout

The checkout must be on branch collaborative-sil with the generated tables
present in data/ (run scripts/collaborative_design.py, collaborative_coupled.py
and collaborative_shortlist.py first; four of the tables are not committed).

Groups:
  A. admitted counts (plan Sec. 6.1 / Fig. 3)
  B. SIL 3 shortlist table (plan Sec. 6.3)
  C. SIL 4 shortlist values and the per-institution preference claim (Sec. 6.4)
  D. capability scenarios (Sec. 7.1-7.3)
  E. coupled-check ratios (Sec. 8.1)
  F. sensitivity of the "no SIL 4 candidate in the original menu" headline
Exit code 0 if every check passes, 1 otherwise.
"""
import sys
import pathlib
import pandas as pd

root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
D = root / "data"
results = []


def check(name, got, want, tol=None):
    if tol is None:
        ok = got == want
    else:
        ok = abs(got - want) <= tol * max(abs(want), 1e-300)
    results.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}: got {got!r}, expected {want!r}")


cnt = pd.read_csv(D / "collab_counts.csv")
sl = pd.read_csv(D / "collab_shortlist.csv")
sc = pd.read_csv(D / "collab_scenarios.csv")
cp = pd.read_csv(D / "collab_coupled.csv")

# A. admitted counts -------------------------------------------------------
want = {("reference", 3, "none"): 11028, ("reference", 3, "1H"): 7692,
        ("reference", 3, "2H"): 8268, ("reference", 4, "none"): 148,
        ("reference", 4, "1H"): 0, ("reference", 4, "2H"): 116,
        ("extended", 3, "none"): 49156, ("extended", 3, "1H"): 39404,
        ("extended", 3, "2H"): 42096, ("extended", 4, "none"): 4354,
        ("extended", 4, "1H"): 1772, ("extended", 4, "2H"): 2730}
for (m, s, r), n in want.items():
    got = int(cnt[(cnt.menu == m) & (cnt.sil == s) & (cnt.route == r)].admitted.iloc[0])
    check(f"A admitted {m} SIL{s} route {r}", got, n)


def row(sil, arch):
    return sl[(sl.sil == sil) & (sl.architecture == arch)].iloc[0]


def worst(r):
    return max(r.coupled_all_leg, r.coupled_pair_all_leg)


# B. SIL 3 table -----------------------------------------------------------
for arch, dc, pfd, cost, peak in (("2oo3", 0.9, 8.269e-5, 38250.43, 0.5310),
                                  ("2oo4", 0.6, 7.934e-5, 40458.05, 0.5544)):
    r = row(3, arch)
    check(f"B SIL3 {arch} DC", float(r.DC), dc)
    check(f"B SIL3 {arch} partial PTI (months)", float(r.partial_PTI_months), 12.0)
    check(f"B SIL3 {arch} full PTI (years)", float(r.full_PTI_years), 5.0)
    check(f"B SIL3 {arch} worst coupled PFD", float(worst(r)), pfd, 5e-4)
    check(f"B SIL3 {arch} cost (CU/yr)", round(float(r.total), 2), cost)
    check(f"B SIL3 {arch} peak utilisation", round(float(r.peak), 4), peak)

# C. SIL 4 values and preferences -----------------------------------------
for arch, dc, surv, ppti, fpti, pfd, cost in (("2oo3", 0.99, 6, 6, 1, 7.323e-6, 52022.79),
                                             ("2oo4", 0.90, 3, 12, 1, 8.357e-6, 51308.52)):
    r = row(4, arch)
    check(f"C SIL4 {arch} DC", float(r.DC), dc)
    check(f"C SIL4 {arch} surveillance (months)", float(r.surveillance_months), float(surv))
    check(f"C SIL4 {arch} partial PTI (months)", float(r.partial_PTI_months), float(ppti))
    check(f"C SIL4 {arch} full PTI (years)", float(r.full_PTI_years), float(fpti))
    check(f"C SIL4 {arch} worst coupled PFD", float(worst(r)), pfd, 5e-4)
    check(f"C SIL4 {arch} cost (CU/yr)", round(float(r.total), 2), cost)
a, b = row(4, "2oo3"), row(4, "2oo4")
check("C SIL4 development burden lower for 2oo4", bool(b.D_burden < a.D_burden), True)
check("C SIL4 qualification burden lower for 2oo4", bool(b.Q_burden < a.Q_burden), True)
check("C SIL4 operations burden lower for 2oo3", bool(a.OM_burden < b.OM_burden), True)
check("C SIL4 2oo4 profile surveils more often than the 2oo3 profile",
      bool(b.surveillance_months < a.surveillance_months), True)
check("C SIL4 qualification review hours higher for 2oo4",
      bool(b.Q_review_hours > a.Q_review_hours), True)
check("C SIL4 cost gap 2oo3 over 2oo4 (%)",
      round(100 * (a.total - b.total) / b.total, 2), 1.39)

# D. capability scenarios --------------------------------------------------
s1 = sc[sc.route == "1H"].set_index(["menu", "scenario", "sil"])


def vote(m, s, sil):
    return s1.loc[(m, s, sil), "architecture"]


def adm(m, s, sil):
    return int(s1.loc[(m, s, sil), "admitted"])


for scen, v3, v4 in (("dc_80", "2oo4", "none"), ("dc_95", "2oo3", "2oo4"),
                     ("reference", "2oo3", "2oo3")):
    check(f"D extended {scen} SIL3 vote", vote("extended", scen, 3), v3)
    check(f"D extended {scen} SIL4 vote", vote("extended", scen, 4), v4)
check("D extended qualification_0.5 SIL3 admitted", adm("extended", "qualification_0.5", 3), 0)
check("D extended qualification_0.5 SIL4 admitted", adm("extended", "qualification_0.5", 4), 0)
check("D extended qualification_0.75 SIL4 admitted", adm("extended", "qualification_0.75", 4), 308)
check("D reference-menu qualification_0.5 SIL3 admitted (not new to the extended menu)",
      adm("reference", "qualification_0.5", 3), 0)
check("D extended full_5y SIL4 vote", vote("extended", "full_5y", 4), "2oo4-D")
check("D extended surveillance_12m SIL4 vote", vote("extended", "surveillance_12m", 4), "2oo4-D")
check("D extended rate_floor_1e-6 SIL4 vote", vote("extended", "rate_floor_1e-6", 4), "2oo4-D")
check("D availability 0.99999 empties the extended SIL3 domain",
      adm("extended", "availability_0.99999", 3), 0)

# E. coupled-check ratios --------------------------------------------------
pv = cp[cp.variant == "pair_and_all_leg"].set_index(["sil", "rule"])
check("E SIL3 minimax fails the coupled check", bool(pv.loc[(3, "minimax"), "passes"]), False)
check("E SIL3 least cost passes the coupled check", bool(pv.loc[(3, "least_cost"), "passes"]), True)
check("E SIL4 least cost fails the coupled check", bool(pv.loc[(4, "least_cost"), "passes"]), False)
check("E SIL4 minimax passes the coupled check", bool(pv.loc[(4, "minimax"), "passes"]), True)
check("E 2oo3 ratio range lower", round(float(cp[(cp.variant == "pair_and_all_leg") & (cp.architecture == "2oo3")].ratio.min()), 2), 1.09)
check("E 2oo3 ratio range upper", round(float(cp[(cp.variant == "pair_and_all_leg") & (cp.architecture == "2oo3")].ratio.max()), 2), 1.14)
check("E 2oo4 ratio", round(float(cp[(cp.variant == "pair_and_all_leg") & (cp.architecture == "2oo4")].ratio.max()), 2), 0.61)

# F. the original-menu SIL 4 headline sits on the SFF band boundary ---------
dc = 0.8
z2 = ((dc - 0.3) / 0.69) ** 2
ld, ls = 1 + 0.10 * z2, 1 + 0.08 * z2          # same law as collaborative_design.sff
check("F nominal SFF at DC 80% (per unit base rate)", round((ls + dc * ld) / (ls + ld), 4), 0.8995)
check("F SFF at DC 80% without diagnostic overhead", round((1 + dc) / 2, 4), 0.9)
check("F reference menu SIL4 admitted when overhead is dropped",
      adm("reference", "sff_no_overhead", 4), 68)
check("F reference menu SIL4 vote when overhead is dropped",
      vote("reference", "sff_no_overhead", 4), "2oo4-D")

print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
