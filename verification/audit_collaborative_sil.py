"""Independent audit of the GAME-SIS collaborative-sil branch.

Usage:
    git worktree add /tmp/collab origin/collaborative-sil
    cd /tmp/collab && python scripts/collaborative_design.py      # writes data/collab_*.csv (about 1 min)
    python scripts/collaborative_coupled.py && python scripts/collaborative_shortlist.py
    python audit_collaborative_sil.py /tmp/collab

Checks (about 40 s):
  A. the numbers in the branch report against the regenerated records;
  B. Route 1H least-cost selections recomputed with an independent gate built from
     the model's own nominal channel rates (not the branch's sff() function);
  C. the branch's money-only agreement against the repository's original
     extended.shared_budget();
  D. scenario records against each scenario's own limits;
  E. SFF of the branch against the model's channel rates, by scenario corner;
  F. sensitivity of the 2oo3/2oo4 cost ranking to the repository's alternative
     (exponential) development-effort law.
  G. size of a coupled re-screen of the boundary band.
Printed values are compared at the printed precision; counts exactly.
"""
import inspect
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
for sub in ("model/decision", "model/dependability", "scripts"):
    sys.path.insert(0, str(ROOT / sub))
import collaborative_design as cd  # noqa: E402
import physical_model as pm  # noqa: E402
import solve as s  # noqa: E402
from extended import shared_budget  # noqa: E402
from compute_physics import SM  # noqa: E402

results = []


def check(name, computed, printed):
    if isinstance(printed, str) and not isinstance(computed, str):
        d = len(printed.split(".")[1]) if "." in printed else 0
        ok = f"{float(computed):.{d}f}" == printed
    else:
        ok = computed == printed
    results.append(ok)
    print(("PASS " if ok else "FAIL ") + f"{name}: {computed!r} vs {printed!r}")


DATA = ROOT / "data"
pol = pd.read_csv(DATA / "collab_policies.csv")
agr = pd.read_csv(DATA / "collab_agreements.csv")
scn = pd.read_csv(DATA / "collab_scenarios.csv")
cnt = pd.read_csv(DATA / "collab_counts.csv")
cpl = pd.read_csv(DATA / "collab_coupled.csv")
att = pd.read_csv(DATA / "collab_shortlist_attempts.csv")

# ---------------------------------------------------------------- A. report numbers
for menu, sil, route, n in (("reference", 3, "1H", 7692), ("reference", 4, "1H", 0), ("extended", 3, "1H", 39404),
                            ("extended", 4, "1H", 1772), ("reference", 3, "2H", 8268), ("reference", 4, "2H", 116),
                            ("extended", 3, "2H", 42096), ("extended", 4, "2H", 2730)):
    v = cnt[(cnt.menu == menu) & (cnt.sil == sil) & (cnt.route == route)].admitted.iloc[0]
    check(f"A admitted {menu} SIL{sil} {route}", int(v), n)
lc1h = pol[(pol.route == "1H") & (pol.rule == "least_cost")].set_index(["menu", "sil"]).architecture
check("A least cost reference SIL3 1H", lc1h[("reference", 3)], "2oo4")
check("A least cost extended SIL3 1H", lc1h[("extended", 3)], "2oo3")
check("A least cost extended SIL4 1H", lc1h[("extended", 4)], "2oo3")
check("A no SIL4 1H policy on the reference menu",
      int(((pol.menu == "reference") & (pol.sil == 4) & (pol.route == "1H")).sum()), 0)
cp = cpl[cpl.variant == "pair_and_all_leg"].set_index(["sil", "rule"])
for sil, rule, vote, add, cou, ok in ((3, "least_cost", "2oo3", "7.460", "8.269", True),
                                      (3, "minimax", "2oo3", "9.000", "9.852", False),
                                      (3, "max_min_margin", "2oo3", "2.373", "2.597", True)):
    r = cp.loc[(sil, rule)]
    check(f"A coupled SIL3 {rule} vote", r.architecture, vote)
    check(f"A coupled SIL3 {rule} additive x1e-5", r.additive * 1e5, add)
    check(f"A coupled SIL3 {rule} pair/all-leg x1e-5", r.coupled * 1e5, cou)
    check(f"A coupled SIL3 {rule} passes", bool(r.passes), ok)
for sil, rule, vote, add, cou, ok in ((4, "least_cost", "2oo3", "8.958", "10.20", False),
                                      (4, "minimax", "2oo4", "8.568", "5.267", True)):
    r = cp.loc[(sil, rule)]
    check(f"A coupled SIL4 {rule} vote", r.architecture, vote)
    check(f"A coupled SIL4 {rule} additive x1e-6", r.additive * 1e6, add)
    check(f"A coupled SIL4 {rule} pair/all-leg x1e-6", r.coupled * 1e6, cou)
    check(f"A coupled SIL4 {rule} passes", bool(r.passes), ok)
sl = att[att.passes].set_index(["sil", "architecture"])
for sil, vote, cost in ((3, "2oo3", "38.250"), (3, "2oo4", "40.458"), (4, "2oo3", "52.023"), (4, "2oo4", "51.309")):
    check(f"A shortlist SIL{sil} {vote} cost kCU", sl.loc[(sil, vote)].cost / 1e3, cost)
check("A shortlist SIL4 2oo3 coupled x1e-6", sl.loc[(4, "2oo3")].pair_all_leg * 1e6, "7.323")
check("A shortlist SIL4 2oo4 coupled x1e-6", max(sl.loc[(4, "2oo4")].all_leg, sl.loc[(4, "2oo4")].pair_all_leg) * 1e6, "8.357")
check("A SIL4 cost gap 2oo3 over 2oo4 %", 100 * (sl.loc[(4, "2oo3")].cost / sl.loc[(4, "2oo4")].cost - 1), "1.39")
a = agr[(agr.menu == "extended") & (agr.captype == "owner_10pct")].set_index(["sil", "route", "disagreement"])
for key, nt, tr in ((("3", "1H", "design_first"), 0, 0), (("3", "1H", "operations_first"), 0, 0), (("3", "1H", "adverse_GNE"), 2, 54),
                    (("4", "1H", "design_first"), 0, 2), (("4", "1H", "operations_first"), 0, 2), (("4", "1H", "adverse_GNE"), 0, 2)):
    r = a.loc[(int(key[0]), key[1], key[2])]
    check(f"A agreement SIL{key[0]} {key[1]} {key[2]} strict without transfer", int(r.strict_no_transfer), nt)
    check(f"A agreement SIL{key[0]} {key[1]} {key[2]} strict with transfer", int(r.strict_transfer), tr)
s5 = scn[(scn.menu == "extended") & (scn.route == "1H")].set_index(["scenario", "sil"]).architecture
for name, v3, v4 in (("reference", "2oo3", "2oo3"), ("dc_80", "2oo4", "none"), ("dc_95", "2oo3", "2oo4"),
                     ("rate_floor_1e-6", "2oo3", "2oo4-D"), ("full_2y", "2oo3", "2oo4"), ("full_5y", "2oo3", "2oo4-D"),
                     ("surveillance_12m", "2oo3", "2oo4-D"), ("development_0.5", "2oo3", "none"), ("operations_0.5", "2oo3", "2oo3"),
                     ("qualification_0.5", "none", "none"), ("no_diversity", "2oo3", "2oo3")):
    check(f"A scenario {name} SIL3", s5[(name, 3)], v3)
    check(f"A scenario {name} SIL4", s5[(name, 4)], v4)
rat = cpl[cpl.variant == "pair_and_all_leg"].groupby("architecture").ratio
check("A coupled/additive ratio, 2oo3 minimum", rat.min()["2oo3"], "1.09")
check("A coupled/additive ratio, 2oo3 maximum", rat.max()["2oo3"], "1.14")
check("A coupled/additive ratio, 2oo4 (both policies)", round(rat.max()["2oo4"], 2), 0.61)
check("A number of selected policies checked with the coupled model", int(len(cpl) / 2), 10)
check("A SIL3 minimax fails coupled while least cost passes (contradicts 'minimax is more robust')",
      bool(cp.loc[(3, "minimax")].passes) is False and bool(cp.loc[(3, "least_cost")].passes) is True, True)

# ---------------------------------------------------------------- B-F. independent recomputation
D, O, aa, nom, w, c, gates = cd.build_menu(extended=True)
MI = pm.MI
TAB = np.array([[0, 1, 2], [1, 2, 3], [2, 3, 4], [3, 4, 4]])


def model_sff(a, z=None):
    z = nom[a] if z is None else z
    return (z[..., MI["lambda_S"]] + z[..., MI["lambda_DD"]]) / (z[..., MI["lambda_S"]] + z[..., MI["lambda_D"]])


gap = max(float(np.abs(model_sff(a) - cd.sff(D, a)[:, None]).max()) for a in aa)
check("E branch SFF equals the model's nominal SFF (max abs difference < 1e-12)", gap < 1e-12, True)
check("E SFF >= DC for every menu row (so DC >= 90% implies SFF >= 90%)",
      bool(all((model_sff(a) >= D[:, 1, None] - 1e-12).all() for a in aa)), True)
corner = {}
for scen in pm.SC:
    v = pm.physics_group(D, O[:1], [(2, 3, 0, 0)], scen)[(2, 3, 0, 0)][:, 0]
    sf = model_sff(None, v)
    corner[scen[0]] = float(sf[np.isclose(D[:, 1], 0.8)].min())
check("E SFF at DC 80%, nominal", corner["nominal"], "0.8995")
check("E SFF at DC 80%, rate corner x0.8", min(corner[k] for k in corner if k.startswith("r0.8")), "0.8884")
check("E SFF at DC 80%, rate corner x1.25 (crosses 90%)", min(corner[k] for k in corner if k.startswith("r1.25")), "0.9106")

for sil, p, vote, cost in ((3, 1e-4, "2oo3", "38250.43"), (4, 1e-5, "2oo3", "50804.79")):
    fs = {a: gates[a] & (w[a][:, :, SM["pfd"], None] <= .9 * p)
          & (TAB[np.digitize(model_sff(a), [.6, .9, .99]), min(a[1] - a[0], 2)][:, :, None] >= sil) for a in aa}
    z = s.global_pick(fs, c)
    check(f"B independent Route 1H SIL{sil} least-cost vote", pm.name(z[0]), vote)
    check(f"B independent Route 1H SIL{sil} least cost CU", c[z[0]]["W"][z[1]], cost)
    w0 = c[z[0]]["W"][z[1]]
    lim = {b: f & (c[b]["W"] <= 1.1 * w0 + 1e-7) for b, f in fs.items()}
    dd = cd.delegated(fs, c, (0, 1, 2))
    ref = c[dd[0]]["B"][dd[1]]
    best = None
    for b, f in lim.items():
        if f.any():
            r = shared_budget(ref, c[b], f)
            if r is not None and (best is None or r[0] > best[0]):
                best = (*r, b)
    rec = a.loc[(sil, "1H", "design_first")]
    if best is None:
        check(f"C original shared_budget agrees: SIL{sil} no agreement", rec.architecture, "none")
    else:
        _, j, net, post, b = best
        check(f"C original shared_budget agrees: SIL{sil} vote", pm.name(b), rec.architecture)
        check(f"C original shared_budget agrees: SIL{sil} burdens",
              bool(np.allclose(post, rec[["post_D", "post_O", "post_Q"]].to_numpy(float), rtol=1e-9)), True)
        check(f"C original shared_budget agrees: SIL{sil} transfers",
              bool(np.allclose(net - c[b]["vals"][j], rec[["transfer_D", "transfer_O", "transfer_Q"]].to_numpy(float), atol=1e-6)), True)

sc2 = scn[scn.architecture != "none"]
limits = {"channel_R_90": ("channel_R1y", 1, .9), "trip_0.003": ("str", -1, .003), "surveillance_6m": ("surveillance_months", 1, 6),
          "surveillance_12m": ("surveillance_months", 1, 12), "full_2y": ("full_PTI_years", 1, 2), "full_5y": ("full_PTI_years", 1, 5),
          "dc_80": ("DC", -1, .8), "dc_95": ("DC", -1, .95), "rate_floor_1e-6": ("lambda_class", 1, 1e-6)}
for name, (col, sign, v) in limits.items():
    x = sc2[sc2.scenario == name][col].to_numpy(float)
    check(f"D scenario {name} respects its own limit", bool((sign * (x - v) >= -1e-12).all()), True)
check("D no_diversity contains no diverse vote", bool((~sc2[sc2.scenario == "no_diversity"].architecture.str.endswith("-D")).all()), True)

src = inspect.getsource(s.costs).replace("180*r+170*r*r", "1040*np.expm1(r)/np.expm1(2.)").replace(
    "160*g+150*g*g", "(160*np.log10(3.5)+150*np.log10(3.5)**2)*np.expm1(3*g)/np.expm1(3*np.log10(3.5))")
ns = dict(vars(s))
exec(src, ns)
alt = {}
for r in att[att.passes].itertuples():
    av = {"2oo3": (2, 3, 0, 0), "2oo4": (2, 4, 0, 0)}[r.architecture]
    i = (int(r.D_id), int(r.O_id), int(r.Q_id))
    alt[(r.sil, r.architecture)] = float(ns["costs"](av, D, O, nom[av])["W"][i] + 250000 * nom[av][i[0], i[1], MI["lco_entries"]])
check("F exponential law: SIL4 2oo3 (DC 99%) cost kCU", alt[(4, "2oo3")] / 1e3, "87.134")
check("F exponential law: SIL4 2oo4 (DC 90%) cost kCU", alt[(4, "2oo4")] / 1e3, "53.431")
check("F exponential law keeps 2oo3 cheaper at SIL3", alt[(3, "2oo3")] < alt[(3, "2oo4")], True)

for sil, p, n in ((3, 1e-4, 11408), (4, 1e-5, 5076)):
    lo, hi = 0.9 * p / 1.37, 0.9 * p / 0.58
    pairs = sum(int(((w[a][:, :, SM["pfd"]] >= lo) & (w[a][:, :, SM["pfd"]] <= hi) & gates[a].any(axis=2)).sum()) for a in aa)
    check(f"G SIL{sil} hardware-operations pairs in the coupled re-screen band", pairs, n)
print(f"\n{sum(results)}/{len(results)} audit checks passed")
sys.exit(0 if all(results) else 1)
