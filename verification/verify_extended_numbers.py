#!/usr/bin/env python3
"""verify_extended_numbers.py
Checks the numbers quoted in the manuscript from the extended analyses
against the full-precision CSVs written by scripts/extended_analyses.py,
band_convergence.py and the joint sensitivity run. Run from the codebase folder:

    python verification/verify_extended_numbers.py [--manuscript DIR]

Each check gives the value exactly as printed in the manuscript. It passes when
the computed value rounds to the printed digits, that is, when it lies within
half a unit of the last printed digit. A whole number printed for a count
must match exactly; a whole number printed for a continuous quantity (such
as a percentage) is treated as rounded to the nearest unit. With
--manuscript, each printed value is also looked up in the manuscript source in
DIR (frontmatter.tex, the article body and supplement_body.tex when present). Exit status 1 if any check fails.
"""
from pathlib import Path
import math
import re
import sys

import numpy as np
import pandas as pd

D = Path(__file__).resolve().parents[1] / "data"
results = []


printed_values = []


def check(name, computed, printed, in_text=True):
    """printed: the value as printed in the manuscript (a string such as "16.52"
    or "35588"), or an exact number for a count that the text does not print.
    in_text=False keeps the rounding check for a value that the archived records
    report but the current manuscript does not print."""
    if isinstance(printed, str):
        value = float(printed.replace(",", ""))
        decimals = len(printed.split(".")[1]) if "." in printed else 0
        is_count = decimals == 0 and float(computed).is_integer()
        atol = 0.0 if is_count else 0.5 * 10.0 ** -decimals + 1e-12
        if in_text:
            printed_values.append((name, printed))
    else:
        value, atol = float(printed), 0.0
    ok = math.isclose(float(computed), value, rel_tol=0.0, abs_tol=atol)
    results.append((ok, name, computed, value))


def at(df, p):
    return df[np.isclose(df.target, p)]


f = pd.read_csv(D / "architecture_funnel.csv")
g = f.groupby("target").sum(numeric_only=True)
check("physical configurations", g.loc[1e-3, "physical"], "207360")
check("PFD-admissible at 1e-3", g.loc[1e-3, "pfd_admissible"], "105964")
check("RAMS-admissible at 1e-3", g.loc[1e-3, "rams_admissible"], "17804")
check("admitted at 1e-3", g.loc[1e-3, "admitted"], "35588")
check("within 10% at 1e-3", g.loc[1e-3, "competitive"], "472")
check("admitted at 1e-2", g.loc[1e-2, "admitted"], "45596")
check("admitted at 1e-5", g.loc[1e-5, "admitted"], "148")
share = [1 - g.loc[p, "rams_admissible"] / g.loc[p, "pfd_admissible"] for p in (1e-2, 1e-3, 1e-4, 1e-5)]
check("other limits remove at least 83%", 100 * min(share), "83")
check("other limits remove at most 86%", 100 * max(share), "86")
check("2oo3-D PFD-admissible at 1e-5", at(f, 1e-5).set_index("architecture").loc["2oo3-D", "pfd_admissible"], "16")
check("votes admitted at 1e-2", (at(f, 1e-2).admitted > 0).sum(), "7")
check("votes admitted at 1e-5", (at(f, 1e-5).admitted > 0).sum(), "2")
r3 = at(f, 1e-3).set_index("architecture")
check("2oo4 cost ratio 1e-3 (13.3%)", 100 * (r3.loc["2oo4", "cost_ratio"] - 1), "13.3")
check("3oo4 cost ratio 1e-3 (17.9%)", 100 * (r3.loc["3oo4", "cost_ratio"] - 1), "17.9")
c = pd.read_csv(D / "architecture_competitors.csv")
cc = lambda p, v: at(c, p).set_index("architecture").loc[v]
check("design-first premium 2oo4 1e-3", 100 * cc(1e-3, "2oo4").seq_premium_this_vote, "17.15")
check("design-first premium 3oo4 1e-3", 100 * cc(1e-3, "3oo4").seq_premium_this_vote, "17.71")
check("design-first premium 2oo4 1e-4", 100 * cc(1e-4, "2oo4").seq_premium_this_vote, "5.35")
check("design-first premium 3oo4 1e-4", 100 * cc(1e-4, "3oo4").seq_premium_this_vote, "12.64")

m = pd.read_csv(D / "rams_margins.csv").set_index("kind")
for k, col, v in [("cheapest_global", "m_pfd", "9.6"), ("sequential", "m_pfd", "20.6"),
                  ("cheapest_global", "m_str", "72.4"), ("sequential", "m_str", "47.7"),
                  ("cheapest_global", "m_channel_R1y", "75.9"), ("sequential", "m_channel_R1y", "24.2"),
                  ("cheapest_global", "m_availability", "98.5"), ("sequential", "m_availability", "97.1")]:
    check(f"margin {col} {k}", 100 * m.loc[k, col], v)
check("trip frequency +89.7%", 100 * (m.loc["sequential", "str"] / m.loc["cheapest_global", "str"] - 1), "89.7")
check("screened PFD -12.2%", 100 * (m.loc["sequential", "pfd"] / m.loc["cheapest_global", "pfd"] - 1), "-12.2")
check("channel reliability -15.49 pp", 100 * (m.loc["cheapest_global", "channel_R1y"] - m.loc["sequential", "channel_R1y"]), "15.49")

cf = pd.read_csv(D / "counterfactual.csv").set_index("case")
A, B, E, F = (cf.loc[k] for k in ("A reference", "B hardware rate", "E hardware rate and diagnostics", "F design-first profile"))
check("B saves 2.250 kCU", (A.cost - B.cost) / 1e3, "2.250")
check("B PFD 4.5x ceiling", 1 - B.m_pfd, "4.5")
check("E PFD 2.6x ceiling", 1 - E.m_pfd, "2.6")
check("F minus E 6.288 kCU", (F.cost - E.cost) / 1e3, "6.288")
check("D PFD 27.8% of ceiling", 100 * (1 - cf.loc["D test and repair policy"].m_pfd), "27.8")
check("C PFD 66.6% of ceiling", 100 * (1 - cf.loc["C diagnostics"].m_pfd), "66.6")
dec = pd.read_csv(D / "decisions.csv")
dd = dec[np.isclose(dec.target, 1e-3) & dec.architecture.eq("2oo3")].set_index("kind")
check("design utilisation 33.43", 100 * dd.loc["cheapest_global", "D_burden"], "33.43")
check("design utilisation 30.15", 100 * dd.loc["sequential", "D_burden"], "30.15")
check("operations utilisation 16.80", 100 * dd.loc["cheapest_global", "OM_burden"], "16.80")
check("operations utilisation 31.19", 100 * dd.loc["sequential", "OM_burden"], "31.19")

ct = pd.read_csv(D / "central_tradeoff.csv")
w10 = ct[ct.premium <= 0.1 + 1e-9]
check("profiles within allowance", len(w10), "472")
check("peak range low", 100 * w10.peak.min(), "43.59")
check("peak range high", 100 * w10.peak.max(), "52.62")
check("min peak within 25%", 100 * ct.peak.min(), "43.30")
check("smallest margin low", 100 * w10.min_margin.min(), "0.35")
check("smallest margin high", 100 * w10.min_margin.max(), "75.2")
alt = at(pd.read_csv(D / "alternative_objectives.csv"), 1e-3).set_index("rule")
check("max-margin profile premium 9.10%", 100 * (alt.loc["max_min_margin", "cost"] / alt.loc["least_cost", "cost"] - 1), "9.10")
check("max-margin PFD margin 77.9%", 100 * alt.loc["max_min_margin", "m_pfd"], "77.9")
check("least-cost peak utilisation 43.69%", 100 * alt.loc["least_cost", "peak"], "43.69")
check("max-margin peak utilisation 47.93%", 100 * alt.loc["max_min_margin", "peak"], "47.93")
check("min-spread cost 34.354 kCU", alt.loc["min_spread", "cost"] / 1e3, "34.354")
check("spread 26.9 pp", 100 * alt.loc["least_cost", "spread"], "26.9")
check("spread 19.0 pp", 100 * alt.loc["min_spread", "spread"], "19.0")

q = pd.read_csv(D / "qualification_activity.csv")
qf = q[q.feasible == True]
act = qf[(qf.D_first_range > 1e-9) | (qf.O_first_range > 1e-9)]
check("qualification grid size", len(q), "384")
check("qualification feasible", len(qf), "165")
check("qualification active", len(act), "16")
check("active threshold 94.7%", 100 * act.max_BQ.min(), "94.7")
check("design-first range 25.3 pp", 100 * act.D_first_range.max(), "25.3")
check("operations-first range 24.2 pp", 100 * act.O_first_range.max(), "24.2")
ex = q[np.isclose(q.qcap, 0.44) & np.isclose(q.audit, 1) & np.isclose(q.target, 1e-3)].iloc[0]
check("example DQO 24.21%", 100 * ex.prem_DQO, "24.21", in_text=False)
check("example DOQ 2.62%", 100 * ex.prem_DOQ, "2.62", in_text=False)

b = pd.read_csv(D / "benchmarks.csv")
ideal, real = b[b.case.str.startswith("independent")], b[b.case.str.startswith("with")]
check("model vs exact max 0.013%", 100 * (ideal.model_pfd_ind / ideal.exact_static - 1).abs().max(), "0.013")
check("IEC vs exact min 0.8%", 100 * (ideal.iec_61508_6 / ideal.exact_static - 1).min(), "0.8")
check("IEC vs exact max 9.6%", 100 * (ideal.iec_61508_6 / ideal.exact_static - 1).max(), "9.6")
check("model/IEC min 1.04", (real.model_pfd / real.iec_61508_6).min(), "1.04")
check("model/IEC max 1.71", (real.model_pfd / real.iec_61508_6).max(), "1.71")

s = pd.read_csv(D / "structure_sensitivity.csv")
s3 = at(s, 1e-3)
check("structure D-first min 12.37", 100 * s3.DOQ_premium.min(), "12.37")
check("structure D-first max 25.24", 100 * s3.DOQ_premium.max(), "25.24")
check("structure O-first min 0.79", 100 * s3.O_first_premium.min(), "0.79")
check("structure O-first max 7.15", 100 * s3.O_first_premium.max(), "7.15")
s34 = s[s.target.isin([1e-3, 1e-4])]
check("structure: operations first lower at 1e-3 and 1e-4", int((s34.O_first_premium < s34.DOQ_premium).sum()), len(s34))

t = pd.read_csv(D / "toy_case.csv")
check("toy Tmax 8.66 months", t.T_max_months.min(), "8.66")
check("leading-term interval 4.33 months", np.sqrt(1e-3) / 1e-5 / 8760 * 12, "4.33")

j = pd.read_csv(D / "joint_sensitivity.csv")
j3, j4, j5 = at(j, 1e-3), at(j, 1e-4), at(j, 1e-5)
check("joint feasible at 1e-3", j3.W0.notna().sum(), "64")
check("joint 2oo3 at 1e-3", (j3.least_vote == "2oo3").sum(), "64")
check("joint median D-first 1e-3", 100 * j3.DOQ_premium.median(), "12.21")
check("joint p5 D-first 1e-3", np.percentile(100 * j3.DOQ_premium, 5), "3.37")
check("joint p95 D-first 1e-3", np.percentile(100 * j3.DOQ_premium, 95), "20.80")
check("joint O-first lower at 1e-3", (j3.O_first_min < j3.D_first_min - 1e-12).sum(), "61")
check("joint median O-first 1e-3", 100 * j3.O_first_min.median(), "1.41")
check("joint shorter interval", (j3.DOQ_partial < j3.least_partial).sum(), "63")
check("joint higher rate", (j3.DOQ_lambda > j3.least_lambda).sum(), "48")
check("joint higher trips", (j3.DOQ_str > j3.least_str + 1e-12).sum(), "52")
check("joint lower PFD", (j3.DOQ_pfd < j3.least_pfd).sum(), "30")
check("joint median D-first 1e-4", 100 * j4.DOQ_premium.median(), "7.79", in_text=False)
check("joint O-first lower at 1e-4", (j4.O_first_min < j4.D_first_min - 1e-12).sum(), "62")
check("joint empty at 1e-5", j5.W0.isna().sum(), "19")
check("joint 2oo4-D at 1e-5", (j5.least_vote == "2oo4-D").sum(), "32")
check("joint 2oo4 at 1e-5", (j5.least_vote == "2oo4").sum(), "9")
check("joint median D-first 1e-5", 100 * j5.DOQ_premium.median(), "0.71", in_text=False)
try:
    from scipy.stats import spearmanr
    check("rank correlation test charge", spearmanr(j3.test, j3.DOQ_premium)[0], "0.43")
    check("rank correlation common cause", spearmanr(j3.ccf, j3.DOQ_premium)[0], "0.27")
    check("infeasibility vs rate", spearmanr(j5.rate, j5.W0.isna())[0], "0.58")
    check("infeasibility vs common cause", spearmanr(j5.ccf, j5.W0.isna())[0], "0.53")
except ImportError:
    pass

bc = pd.read_csv(D / "band_convergence.csv")
for p in (1e-3, 1e-4):
    x = at(bc, p)
    check(f"band: one final premium at {p}", x.final_pct.round(6).nunique(), "1")
    check(f"band: one binding premium at {p}", x.binding_pct.round(6).nunique(), "1")
wide = bc[bc.width > 0]
check("band ratio min 0.58", wide.ratio_min.min(), "0.58")
check("band ratio max 1.37", wide.ratio_max.max(), "1.37")
check("band W0 at 1e-5 from 20%", at(bc, 1e-5).query("width >= 0.2").W0.max() / 1e3, "56.766")

o = pd.read_csv(D / "orders.csv")
o2 = at(o, 1e-2).set_index("order")
check("1e-2 design first 1.25%", 100 * o2.loc["DOQ", "premium"], "1.25")
check("1e-2 operations first 1.87%", 100 * o2.loc["ODQ", "premium"], "1.87")

sc = pd.read_csv(D / "designfirst_schedules.csv")
check("design-first hardware: full tests annual only", float(sc.full_years.max()), "1")
check("design-first hardware: longest partial 6 months", sc.partial_months.max(), "6")
check("six-month schedule needs enhanced procedures", sc[sc.partial_months.eq(6)].enhanced.min(), "1")
ch = sc[sc.chosen].iloc[0]
check("chosen schedule quarterly", ch.partial_months, "3")
check("chosen operations utilisation 31.19%", 100 * ch.B_O, "31.19")
alt6 = sc[sc.partial_months.eq(6) & sc.Q_id.eq(ch.Q_id)].B_O.min()
check("six-month alternative utilisation 31.79%", 100 * alt6, "31.79")

check("chosen schedule cost 36.735 kCU", ch.cost / 1e3, "36.735")
check("six-month alternative cost 36.579 kCU", sc[sc.partial_months.eq(6) & sc.Q_id.eq(ch.Q_id)].cost.min() / 1e3, "36.579")

# Operations-first and binding-cap columns of the worked-policy table (article Table 3)
o5 = at(o, 1e-5).set_index("order")
check("1e-5 operations first 0.77%", 100 * o5.loc["ODQ", "premium"], "0.77")
o3 = at(o, 1e-3).set_index("order").loc["ODQ"]
of = ct.iloc[(ct.cost - o3.cost).abs().argsort().iloc[0]]
check("operations-first profile is the 32.722 kCU profile", of.cost / 1e3, "32.722")
check("operations-first partial test 12 months", of.partial_months, "12")
check("operations-first full test 5 years", of.full_years, "5")
check("operations-first worst PFD 60.4% of ceiling", 100 * of.pfd / 9e-4, "60.4")
check("operations-first spurious trips 0.0022 per year", of["str"], "0.0022")
check("operations-first channel reliability 0.928", of.channel_R1y, "0.928")
check("operations-first peak utilisation 46.09%", 100 * of.peak, "46.09")
bc_ = ct.iloc[(ct.cost - 33644.357).abs().argsort().iloc[0]]
check("binding-cap worst PFD 94.8% of ceiling", 100 * bc_.pfd / 9e-4, "94.8")
check("binding-cap spurious trips 0.0028 per year", bc_["str"], "0.0028")
check("binding-cap channel reliability 0.778", bc_.channel_R1y, "0.778")

# Article Table 3 (competitor extract), Fig. 3 text, Fig. 4c, Fig. 7, Fig. 8 and Table 7
c3 = at(c, 1e-3).set_index("architecture")
for v, cov, surv, tests, pfd, peak, cost, ratio in (("2oo3", "60", "12", "3", "90.4", "43.69", "31.526", "1.000"),
                                                   ("2oo4", "30", "12", "4", "82.0", "48.69", "35.715", "1.133"),
                                                   ("3oo4", "60", "6", "8", "93.3", "49.92", "37.161", "1.179")):
    r = c3.loc[v]
    check(f"Table 3 {v} coverage", 100 * r.DC, cov)
    check(f"Table 3 {v} surveillance months", r.surveillance_months, surv)
    check(f"Table 3 {v} channel tests per year", r.channel_tests_per_year, tests)
    check(f"Table 3 {v} worst PFD / 0.90p", 100 * (1 - r.m_pfd), pfd)
    check(f"Table 3 {v} peak utilisation", 100 * r.peak, peak)
    check(f"Table 3 {v} annual cost", r.cost / 1e3, cost)
    check(f"Table 3 {v} cost relative to 2oo3", r.cost / c3.loc["2oo3", "cost"], ratio)
    check(f"Table 3 {v} base rate 3e-6", r.lambda_class * 1e6, 3)
    check(f"Table 3 {v} partial 12 months", r.partial_months, 12)
    check(f"Table 3 {v} full 2 years", r.full_years, 2)
check("2oo4 peak rise 5.0 pp", 100 * (c3.loc["2oo4", "peak"] - c3.loc["2oo3", "peak"]), "5.0")
check("3oo4 peak rise 6.2 pp", 100 * (c3.loc["3oo4", "peak"] - c3.loc["2oo3", "peak"]), "6.2")
mx = alt.loc["max_min_margin"]
lc = alt.loc["least_cost"]
check("max-margin profile keeps the least-cost base rate", mx.lambda_class, lc.lambda_class)
check("max-margin profile keeps the partial interval", mx.partial_months, lc.partial_months)
check("max-margin profile keeps the full interval", mx.full_years, lc.full_years)
check("max-margin coverage 80%", 100 * mx.DC, "80")
check("max-margin profile adds enhanced common-cause controls", mx.CCF_control, 1)
check("least-cost profile has standard common-cause controls", lc.CCF_control, 0)
check("qualification sets the least-cost peak", lc.peak, lc.B_Q)
check("qualification sets the max-margin peak", mx.peak, mx.B_Q)
cal = {"least cost": (12, 2), "design first": (3, 1), "binding cap": (6, 1)}
for name, (pm_, fy) in cal.items():
    full = 24 // (12 * fy)
    partial = 24 // pm_ - full
    print(f"calendar {name}: {partial} partial + {full} full over two years")
check("calendar least cost 1 partial", 24 // 12 - 24 // 24, "1")
check("calendar design first 6 partial", 24 // 3 - 24 // 12, "6")
check("calendar binding cap 2 partial", 24 // 6 - 24 // 12, "2")
check("calendar extra proof tests over three channels", 3 * ((24 // 3) - (24 // 12)), "18")
eb = pd.read_csv(D / "exact_budget.csv")
row = eb[np.isclose(eb.allowance_pct, 6.7190, atol=5e-5)].iloc[0]
prev = eb[eb.allowance_pct < row.allowance_pct].iloc[-1]
check("sweep six-month threshold 6.7190%", row.allowance_pct, "6.7190")
check("sweep six-month interval", row.partial_months, "6")
check("sweep sequential peak before 43.75%", prev.peak_pct, "43.75")
check("sweep sequential peak after 45.13%", row.peak_pct, "45.13")
check("sweep rise 1.38 pp", row.peak_pct - prev.peak_pct, "1.38")
check("sweep central minimax 43.59%", row.central_pct, "43.59")
check("sweep thresholds after the initial row", len(eb) - 1, "6")
sw = pd.read_csv(D / "screening_sobol_winners.csv")
central = {1e-2: "2oo3", 1e-3: "2oo3", 1e-4: "2oo3", 1e-5: "2oo4-D"}
for p_, any_pass, wins in ((1e-2, "32", "31"), (1e-3, "28", "28"), (1e-4, "28", "12"), (1e-5, "11", "11")):
    g_ = sw[np.isclose(sw.target, p_)].winner
    check(f"local draws at {p_:g}", len(g_), "32")
    check(f"local any retained candidate passes at {p_:g}", g_.ne("none").sum(), any_pass)
check("local central wins at 1e-3", (sw[np.isclose(sw.target, 1e-3)].winner == "2oo3").sum(), "21")
check("local central wins at 1e-4", (sw[np.isclose(sw.target, 1e-4)].winner == "2oo3").sum(), "12")
check("local central wins at 1e-2", (sw[np.isclose(sw.target, 1e-2)].winner == "2oo3").sum(), "31")
check("local central wins at 1e-5", (sw[np.isclose(sw.target, 1e-5)].winner == "2oo4-D").sum(), "11")
check("local none passes at 1e-5", (sw[np.isclose(sw.target, 1e-5)].winner == "none").sum(), "21")
se = pd.read_csv(D / "sensitivity.csv").set_index(["case", "capacity_scale"])
base = se.loc[("baseline", 1.0)]
for lab, r_, w0, ws, eps in (("reference", base, "31.526", "36.735", "16.52"),
                             ("test x0.5", se[se.index.get_level_values(0).str.fullmatch("test_price")].iloc[0], "30.401", "32.985", "8.50"),
                             ("test x2", se[se.index.get_level_values(0).str.fullmatch("test_price")].iloc[1], "33.776", "44.235", "30.97")):
    check(f"Table 7 1e-3 {lab} W0", r_.W0 / 1e3, w0)
    check(f"Table 7 1e-3 {lab} Ws", r_.seq_cost / 1e3, ws)
    check(f"Table 7 1e-3 {lab} premium", 100 * r_.epsilon, eps)
pr = pd.read_csv(D / "preferences.csv")
pr4 = at(pr, 1e-4).set_index(["preference", "budget"])
check("Table 7 1e-4 reference Ws", pr4.loc[("lexicographic", "final"), "cost"] / 1e3, "39.572")
check("Table 7 1e-4 reference premium", pr4.loc[("lexicographic", "final"), "premium_pct"], "9.02")
check("Table 7 1e-4 hours priority Ws", pr4.loc[("hours only", "final"), "cost"] / 1e3, "40.804")
check("Table 7 1e-4 hours priority premium", pr4.loc[("hours only", "final"), "premium_pct"], "12.41")
check("Table 7 1e-4 hours priority under binding cap", pr4.loc[("hours only", "binding"), "premium_pct"], "9.02")
check("Table 7 1e-4 W0 36.299", pr4.loc[("hours only", "final"), "cost"] / (1 + pr4.loc[("hours only", "final"), "premium_pct"] / 100) / 1e3, "36.299")
check("four-leaf case premium 22.22%", 100 * (11 / 9 - 1), "22.22")

# Fig. 1b: the screen at 1e-3 counted as profiles (figure labels, not printed in the text)
check("Fig. 1b profiles before screening", 2 * g.loc[1e-3, "physical"], "414720")
check("Fig. 1b PFD-admissible profiles", 2 * g.loc[1e-3, "pfd_admissible"], "211928", in_text=False)
check("Fig. 1b profiles meeting all six limits", g.loc[1e-3, "profiles_with_q"], "35608", in_text=False)

if "--manuscript" in sys.argv:
    ms = Path(sys.argv[sys.argv.index("--manuscript") + 1])
    names = ["frontmatter.tex", "body.tex", "main_body.tex", "supplement_body.tex"]
    text = " ".join((ms / f).read_text(encoding="utf-8") for f in names if (ms / f).exists())
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)          # 35,588 -> 35588
    for name, printed in printed_values:
        bare = printed.replace(",", "").lstrip("-")
        found = re.search(r"(?<![\d.])" + re.escape(bare) + r"(?![\d])", text) is not None
        results.append((found, f"printed in manuscript: {name} = {printed}", float(found), 1.0))

bad = [r for r in results if not r[0]]
for ok, name, comp, rep in results:
    print(("PASS " if ok else "FAIL ") + f"{name}: computed {comp:.6g}, reported {rep:.6g}")
print(f"\n{len(results) - len(bad)}/{len(results)} checks passed")
sys.exit(1 if bad else 0)
