#!/usr/bin/env python3
"""verify_extended_numbers.py
Checks the numbers quoted in the manuscript from the extended analyses
against the CSVs written by scripts/extended_analyses.py, band_convergence.py
and the joint sensitivity run. Run from the codebase folder:

    python verification/verify_extended_numbers.py

Exit status 1 if any check fails.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

D = Path(__file__).resolve().parents[1] / "data"
results = []


def check(name, computed, reported, tol=5e-3):
    ok = abs(computed - reported) <= tol * max(1.0, abs(reported))
    results.append((ok, name, computed, reported))


def at(df, p):
    return df[np.isclose(df.target, p)]


f = pd.read_csv(D / "architecture_funnel.csv")
g = f.groupby("target").sum(numeric_only=True)
check("physical configurations", g.loc[1e-3, "physical"], 207360, 0)
check("PFD-admissible at 1e-3", g.loc[1e-3, "pfd_admissible"], 105964, 0)
check("RAMS-admissible at 1e-3", g.loc[1e-3, "rams_admissible"], 17804, 0)
check("admitted at 1e-3", g.loc[1e-3, "admitted"], 35588, 0)
check("within 10% at 1e-3", g.loc[1e-3, "competitive"], 472, 0)
check("admitted at 1e-2", g.loc[1e-2, "admitted"], 45596, 0)
check("admitted at 1e-5", g.loc[1e-5, "admitted"], 148, 0)
share = [1 - g.loc[p, "rams_admissible"] / g.loc[p, "pfd_admissible"] for p in (1e-2, 1e-3, 1e-4, 1e-5)]
check("other limits remove at least 83%", 100 * min(share), 83, 0.01)
check("other limits remove at most 86%", 100 * max(share), 86, 0.01)
check("2oo3-D PFD-admissible at 1e-5", at(f, 1e-5).set_index("architecture").loc["2oo3-D", "pfd_admissible"], 16, 0)
check("votes admitted at 1e-2", (at(f, 1e-2).admitted > 0).sum(), 7, 0)
check("votes admitted at 1e-5", (at(f, 1e-5).admitted > 0).sum(), 2, 0)
r3 = at(f, 1e-3).set_index("architecture")
check("2oo4 cost ratio 1e-3 (13.3%)", 100 * (r3.loc["2oo4", "cost_ratio"] - 1), 13.3, 0.004)
check("3oo4 cost ratio 1e-3 (17.9%)", 100 * (r3.loc["3oo4", "cost_ratio"] - 1), 17.9, 0.004)
c = pd.read_csv(D / "architecture_competitors.csv")
cc = lambda p, v: at(c, p).set_index("architecture").loc[v]
check("design-first premium 2oo4 1e-3", 100 * cc(1e-3, "2oo4").seq_premium_this_vote, 17.15)
check("design-first premium 3oo4 1e-3", 100 * cc(1e-3, "3oo4").seq_premium_this_vote, 17.71)
check("design-first premium 2oo4 1e-4", 100 * cc(1e-4, "2oo4").seq_premium_this_vote, 5.35)
check("design-first premium 3oo4 1e-4", 100 * cc(1e-4, "3oo4").seq_premium_this_vote, 12.64)

m = pd.read_csv(D / "rams_margins.csv").set_index("kind")
for k, col, v in [("cheapest_global", "m_pfd", 9.6), ("sequential", "m_pfd", 20.6),
                  ("cheapest_global", "m_str", 72.4), ("sequential", "m_str", 47.7),
                  ("cheapest_global", "m_channel_R1y", 75.9), ("sequential", "m_channel_R1y", 24.2),
                  ("cheapest_global", "m_availability", 98.5), ("sequential", "m_availability", 97.1)]:
    check(f"margin {col} {k}", 100 * m.loc[k, col], v, 0.006)
check("trip frequency +89.7%", 100 * (m.loc["sequential", "str"] / m.loc["cheapest_global", "str"] - 1), 89.7, 0.002)
check("screened PFD -12.2%", 100 * (m.loc["sequential", "pfd"] / m.loc["cheapest_global", "pfd"] - 1), -12.2, 0.004)
check("channel reliability -15.49 pp", 100 * (m.loc["cheapest_global", "channel_R1y"] - m.loc["sequential", "channel_R1y"]), 15.49, 0.001)

cf = pd.read_csv(D / "counterfactual.csv").set_index("case")
A, B, E, F = (cf.loc[k] for k in ("A reference", "B hardware rate", "E hardware rate and diagnostics", "F design-first profile"))
check("B saves 2.250 kCU", (A.cost - B.cost) / 1e3, 2.250)
check("B PFD 4.5x ceiling", 1 - B.m_pfd, 4.5, 0.01)
check("E PFD 2.6x ceiling", 1 - E.m_pfd, 2.6, 0.02)
check("F minus E 6.288 kCU", (F.cost - E.cost) / 1e3, 6.288)
check("D PFD 27.8% of ceiling", 100 * (1 - cf.loc["D test and repair policy"].m_pfd), 27.8, 0.002)
check("C PFD 66.6% of ceiling", 100 * (1 - cf.loc["C diagnostics"].m_pfd), 66.6, 0.001)
dec = pd.read_csv(D / "decisions.csv")
dd = dec[np.isclose(dec.target, 1e-3) & dec.architecture.eq("2oo3")].set_index("kind")
check("design utilisation 33.43", 100 * dd.loc["cheapest_global", "D_burden"], 33.43, 1.6e-4)
check("design utilisation 30.15", 100 * dd.loc["sequential", "D_burden"], 30.15, 1.6e-4)
check("operations utilisation 16.80", 100 * dd.loc["cheapest_global", "OM_burden"], 16.80, 1.6e-4)
check("operations utilisation 31.19", 100 * dd.loc["sequential", "OM_burden"], 31.19, 1.6e-4)

ct = pd.read_csv(D / "central_tradeoff.csv")
w10 = ct[ct.premium <= 0.1 + 1e-9]
check("profiles within allowance", len(w10), 472, 0)
check("peak range low", 100 * w10.peak.min(), 43.59, 1e-4)
check("peak range high", 100 * w10.peak.max(), 52.62, 1e-4)
check("min peak within 25%", 100 * ct.peak.min(), 43.30, 1e-4)
check("smallest margin low", 100 * w10.min_margin.min(), 0.35, 0.02)
check("smallest margin high", 100 * w10.min_margin.max(), 75.2, 0.001)
alt = at(pd.read_csv(D / "alternative_objectives.csv"), 1e-3).set_index("rule")
check("max-margin profile premium 9.09%", 100 * (alt.loc["max_min_margin", "cost"] / alt.loc["least_cost", "cost"] - 1), 9.09, 0.001)
check("max-margin PFD margin 77.9%", 100 * alt.loc["max_min_margin", "m_pfd"], 77.9, 0.001)
check("min-spread cost 34.354 kCU", alt.loc["min_spread", "cost"] / 1e3, 34.354, 1e-4)
check("spread 26.9 pp", 100 * alt.loc["least_cost", "spread"], 26.9, 0.002)
check("spread 19.0 pp", 100 * alt.loc["min_spread", "spread"], 19.0, 0.003)

q = pd.read_csv(D / "qualification_activity.csv")
qf = q[q.feasible == True]
act = qf[(qf.D_first_range > 1e-9) | (qf.O_first_range > 1e-9)]
check("qualification grid size", len(q), 384, 0)
check("qualification feasible", len(qf), 165, 0)
check("qualification active", len(act), 16, 0)
check("active threshold 94.7%", 100 * act.max_BQ.min(), 94.7, 0.001)
check("design-first range 25.3 pp", 100 * act.D_first_range.max(), 25.3, 0.002)
check("operations-first range 24.2 pp", 100 * act.O_first_range.max(), 24.2, 0.002)
ex = q[np.isclose(q.qcap, 0.44) & np.isclose(q.audit, 1) & np.isclose(q.target, 1e-3)].iloc[0]
check("example DQO 24.21%", 100 * ex.prem_DQO, 24.21, 1e-3)
check("example DOQ 2.62%", 100 * ex.prem_DOQ, 2.62, 2e-3)

b = pd.read_csv(D / "benchmarks.csv")
ideal, real = b[b.case.str.startswith("independent")], b[b.case.str.startswith("with")]
check("model vs exact max 0.013%", 100 * (ideal.model_pfd_ind / ideal.exact_static - 1).abs().max(), 0.013, 0.01)
check("IEC vs exact min 0.8%", 100 * (ideal.iec_61508_6 / ideal.exact_static - 1).min(), 0.8, 0.05)
check("IEC vs exact max 9.6%", 100 * (ideal.iec_61508_6 / ideal.exact_static - 1).max(), 9.6, 0.005)
check("model/IEC min 1.04", (real.model_pfd / real.iec_61508_6).min(), 1.04, 0.005)
check("model/IEC max 1.71", (real.model_pfd / real.iec_61508_6).max(), 1.71, 0.005)

s = pd.read_csv(D / "structure_sensitivity.csv")
s3 = at(s, 1e-3)
check("structure D-first min 12.37", 100 * s3.DOQ_premium.min(), 12.37, 1e-3)
check("structure D-first max 25.24", 100 * s3.DOQ_premium.max(), 25.24, 1e-3)
check("structure O-first min 0.79", 100 * s3.O_first_premium.min(), 0.79, 0.01)
check("structure O-first max 7.15", 100 * s3.O_first_premium.max(), 7.15, 1e-3)
s34 = s[s.target.isin([1e-3, 1e-4])]
check("structure: operations first lower at 1e-3 and 1e-4", int((s34.O_first_premium < s34.DOQ_premium).sum()), len(s34), 0)

t = pd.read_csv(D / "toy_case.csv")
check("toy Tmax 8.66 months", t.T_max_months.min(), 8.66, 1e-3)
check("leading-term interval 4.33 months", np.sqrt(1e-3) / 1e-5 / 8760 * 12, 4.33, 1e-3)

j = pd.read_csv(D / "joint_sensitivity.csv")
j3, j4, j5 = at(j, 1e-3), at(j, 1e-4), at(j, 1e-5)
check("joint feasible at 1e-3", j3.W0.notna().sum(), 64, 0)
check("joint 2oo3 at 1e-3", (j3.least_vote == "2oo3").sum(), 64, 0)
check("joint median D-first 1e-3", 100 * j3.DOQ_premium.median(), 12.21, 1e-3)
check("joint p5 D-first 1e-3", np.percentile(100 * j3.DOQ_premium, 5), 3.37, 2e-3)
check("joint p95 D-first 1e-3", np.percentile(100 * j3.DOQ_premium, 95), 20.80, 1e-3)
check("joint O-first lower at 1e-3", (j3.O_first_min < j3.D_first_min - 1e-12).sum(), 61, 0)
check("joint median O-first 1e-3", 100 * j3.O_first_min.median(), 1.41, 4e-3)
check("joint shorter interval", (j3.DOQ_partial < j3.least_partial).sum(), 63, 0)
check("joint higher rate", (j3.DOQ_lambda > j3.least_lambda).sum(), 48, 0)
check("joint higher trips", (j3.DOQ_str > j3.least_str + 1e-12).sum(), 52, 0)
check("joint lower PFD", (j3.DOQ_pfd < j3.least_pfd).sum(), 30, 0)
check("joint median D-first 1e-4", 100 * j4.DOQ_premium.median(), 7.79, 1e-3)
check("joint O-first lower at 1e-4", (j4.O_first_min < j4.D_first_min - 1e-12).sum(), 62, 0)
check("joint empty at 1e-5", j5.W0.isna().sum(), 19, 0)
check("joint 2oo4-D at 1e-5", (j5.least_vote == "2oo4-D").sum(), 32, 0)
check("joint 2oo4 at 1e-5", (j5.least_vote == "2oo4").sum(), 9, 0)
check("joint median D-first 1e-5", 100 * j5.DOQ_premium.median(), 0.71, 0.01)
try:
    from scipy.stats import spearmanr
    check("rank correlation test charge", spearmanr(j3.test, j3.DOQ_premium)[0], 0.43, 0.02)
    check("rank correlation common cause", spearmanr(j3.ccf, j3.DOQ_premium)[0], 0.27, 0.03)
    check("infeasibility vs rate", spearmanr(j5.rate, j5.W0.isna())[0], 0.58, 0.02)
    check("infeasibility vs common cause", spearmanr(j5.ccf, j5.W0.isna())[0], 0.53, 0.02)
except ImportError:
    pass

bc = pd.read_csv(D / "band_convergence.csv")
for p in (1e-3, 1e-4):
    x = at(bc, p)
    check(f"band: one final premium at {p}", x.final_pct.round(6).nunique(), 1, 0)
    check(f"band: one binding premium at {p}", x.binding_pct.round(6).nunique(), 1, 0)
wide = bc[bc.width > 0]
check("band ratio min 0.58", wide.ratio_min.min(), 0.585, 0.01)
check("band ratio max 1.37", wide.ratio_max.max(), 1.365, 0.005)
check("band W0 at 1e-5 from 20%", at(bc, 1e-5).query("width >= 0.2").W0.max() / 1e3, 56.766, 1e-5)

o = pd.read_csv(D / "orders.csv")
o2 = at(o, 1e-2).set_index("order")
check("1e-2 design first 1.25%", 100 * o2.loc["DOQ", "premium"], 1.25, 4e-3)
check("1e-2 operations first 1.87%", 100 * o2.loc["ODQ", "premium"], 1.87, 2e-3)

sc = pd.read_csv(D / "designfirst_schedules.csv")
check("design-first hardware: full tests annual only", float(sc.full_years.max()), 1, 0)
check("design-first hardware: longest partial 6 months", sc.partial_months.max(), 6, 0)
check("six-month schedule needs enhanced procedures", sc[sc.partial_months.eq(6)].enhanced.min(), 1, 0)
ch = sc[sc.chosen].iloc[0]
check("chosen schedule quarterly", ch.partial_months, 3, 0)
check("chosen operations utilisation 31.19%", 100 * ch.B_O, 31.19, 1.6e-4)
alt6 = sc[sc.partial_months.eq(6) & sc.Q_id.eq(ch.Q_id)].B_O.min()
check("six-month alternative utilisation 31.79%", 100 * alt6, 31.79, 1.6e-4)

check("chosen schedule cost 36.735 kCU", ch.cost / 1e3, 36.735, 1e-4)
check("six-month alternative cost 36.579 kCU", sc[sc.partial_months.eq(6) & sc.Q_id.eq(ch.Q_id)].cost.min() / 1e3, 36.579, 1e-4)

hl = (Path(__file__).resolve().parents[1] / "Highlights.txt")
if hl.exists():
    lines = [x.strip() for x in hl.read_text(encoding="utf-8").splitlines() if x.strip()]
    for x in lines:
        results.append((len(x) <= 85, f"Highlight <= 85 chars: '{x[:40]}...'", len(x), 85))
    results.append((3 <= len(lines) <= 5, "Highlight count 3-5", len(lines), 5))

bad = [r for r in results if not r[0]]
for ok, name, comp, rep in results:
    print(("PASS " if ok else "FAIL ") + f"{name}: computed {comp:.6g}, reported {rep:.6g}")
print(f"\n{len(results) - len(bad)}/{len(results)} checks passed")
sys.exit(1 if bad else 0)
