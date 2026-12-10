"""Write the LaTeX bodies of the tables produced from extended_analyses.py.

Reads data/*.csv written by extended_analyses.py, band_convergence.py and the
joint sensitivity run, and writes sections/ext_*.tex. Each file holds only the
tabular environment, so the manuscript keeps its own captions and labels.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data"
S = ROOT / "sections"
TARGETS = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6]
TL = [rf"$10^{{-{k}}}$" for k in range(2, 7)]
VOTES = ["1oo2", "1oo3", "1oo4", "2oo3", "2oo4", "3oo4", "2oo4-M",
         "1oo2-D", "1oo3-D", "2oo3-D", "2oo4-D", "2oo4-M-D"]


def thousands(x):
    return f"{int(x):,}"


def sci(x, digits=3):
    m, e = f"{x:.{digits-1}e}".split("e")
    return rf"${m}\times10^{{{int(e)}}}$"


def write(name, text):
    (S / f"ext_{name}.tex").write_text(text, encoding="utf-8")


def funnel():
    f = pd.read_csv(D / "architecture_funnel.csv")
    g = f.groupby("target").sum(numeric_only=True).reindex(TARGETS)
    rows = [("Physical configurations", "physical"), ("PFD within $0.90p$", "pfd_admissible"),
            ("Other RAMS limits met", "rams_admissible"), ("With both qualification workflows", "profiles_with_q"),
            ("Departmental capacities met (admitted)", "capacity_admissible"),
            (r"Within $1.10W_0$", "competitive")]
    out = [r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule", "Screening stage & " + " & ".join(TL) + r"\\", r"\midrule"]
    for label, col in rows:
        out.append(label + " & " + " & ".join(thousands(v) for v in g[col]) + r"\\")
    votes = []
    for p in TARGETS:
        sub = f[np.isclose(f.target, p) & f.admitted.gt(0)]
        votes.append(str(sub.architecture.nunique()))
    out.append("Architectures admitted & " + " & ".join(votes) + r"\\")
    out += [r"\bottomrule", r"\end{tabular}"]
    write("funnel", "\n".join(out) + "\n")


def matrix():
    f = pd.read_csv(D / "architecture_funnel.csv")
    out = [r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule", "Vote & " + " & ".join(TL) + r"\\", r"\midrule"]
    for v in VOTES:
        cells = []
        for p in TARGETS:
            r = f[np.isclose(f.target, p) & f.architecture.eq(v)].iloc[0]
            if r.pfd_admissible == 0:
                cells.append("P")
            elif r.rams_admissible == 0:
                cells.append("R")
            elif r.admitted == 0:
                cells.append("C")
            else:
                s = f"{r.cost_ratio:.3f}"
                cells.append(r"\textbf{" + s + "}" if abs(r.cost_ratio-1) < 1e-12 else s)
        out.append(v + " & " + " & ".join(cells) + r"\\")
    out += [r"\bottomrule", r"\end{tabular}"]
    write("matrix", "\n".join(out) + "\n")


def competitors():
    c = pd.read_csv(D / "architecture_competitors.csv")
    picks = [(1e-3, "2oo3"), (1e-3, "2oo4"), (1e-3, "3oo4"), (1e-4, "2oo3"), (1e-4, "2oo4"),
             (1e-4, "3oo4"), (1e-5, "2oo4-D"), (1e-5, "2oo4-M-D")]
    rows = [r for p, v in picks for r in [c[np.isclose(c.target, p) & c.architecture.eq(v)].iloc[0]]]
    W0 = {p: c[np.isclose(c.target, p)].cost.min() for p in (1e-3, 1e-4, 1e-5)}
    lines = [
        ("Base rate ($10^{-6}\\hr$)", [f"{r.lambda_class*1e6:g}" for r in rows]),
        ("Diagnostic coverage (\\%)", [f"{100*r.DC:.0f}" for r in rows]),
        ("Partial test (months)", [f"{r.partial_months:g}" for r in rows]),
        ("Full test (years)", [f"{r.full_years:g}" for r in rows]),
        ("Channel tests per year", [f"{r.channel_tests_per_year:g}" for r in rows]),
        ("PFD / $0.90p$ (\\%)", [f"{100*(1-r.m_pfd):.1f}" for r in rows]),
        ("Spurious trips per year", [f"{r['str']:.4f}" for r in rows]),
        ("Channel reliability", [f"{r.channel_R1y:.3f}" for r in rows]),
        ("Unavailability (h/yr)", [f"{8760*(1-r.availability):.2f}" for r in rows]),
        ("Peak utilisation (\\%)", [f"{100*r.peak:.1f}" for r in rows]),
        ("Annual cost (kCU)", [f"{r.cost/1e3:.3f}" for r in rows]),
        ("Cost ratio to $W_0$", [f"{r.cost/W0[r.target]:.3f}" for r in rows]),
        ("Design-first premium (\\%)", [f"{100*r.seq_premium_this_vote:.2f}" for r in rows]),
    ]
    out = [r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{@{}lrrrrrrrr@{}}", r"\toprule",
           r" & \multicolumn{3}{c}{$p=10^{-3}$} & \multicolumn{3}{c}{$p=10^{-4}$} & \multicolumn{2}{c}{$p=10^{-5}$}\\",
           r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(l){8-9}",
           " & " + " & ".join(r.architecture for r in rows) + r"\\", r"\midrule"]
    for label, cells in lines:
        out.append(label + " & " + " & ".join(cells) + r"\\")
    out += [r"\bottomrule", r"\end{tabular}"]
    write("competitors", "\n".join(out) + "\n")


def margins():
    m = pd.read_csv(D / "rams_margins.csv").set_index("kind")
    names = [("cheapest_global", "Least cost, minimax"), ("sequential", "Final check"),
             ("binding_cap", "Binding cap")]
    cols = [("m_pfd", "PFD"), ("m_availability", r"\makecell[r]{Avail-\\ability}"), ("m_str", r"\makecell[r]{Trip\\frequency}"),
            ("m_channel_R1y", r"\makecell[r]{Channel\\reliability}"), ("m_restoration24", r"\makecell[r]{Restoration\\in 24 h}")]
    out = [r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule", "Policy & " + " & ".join(c for _, c in cols) + r"\\",
           r"\midrule"]
    for k, label in names:
        out.append(label + " & " + " & ".join(f"{100*m.loc[k, c]:.1f}" for c, _ in cols) + r"\\")
    out += [r"\bottomrule", r"\end{tabular}"]
    write("margins", "\n".join(out) + "\n")


def counterfactual():
    cf = pd.read_csv(D / "counterfactual.csv")
    short = {"A": "A: reference", "B": "B: rate", "C": "C: coverage", "D": "D: tests", "E": "E: rate, coverage",
             "F": "F: design first"}
    out = [r"\setlength{\tabcolsep}{3.3pt}", r"\begin{tabular}{@{}lrrrrrrrrl@{}}", r"\toprule",
           r"Case & \makecell[r]{$\lambda$\\($10^{-6}\hr$)} & \makecell[r]{$c$\\(\%)} & \makecell[r]{Partial\\(mo)} & "
           r"\makecell[r]{Full\\(yr)} & \makecell[r]{PFD /\\$0.90p$ (\%)} & \makecell[r]{Trips\\per year} & "
           r"\makecell[r]{Channel\\reliability} & \makecell[r]{Cost\\(kCU/yr)} & Admitted\\", r"\midrule"]
    for r in cf.itertuples():
        adm = "Yes" if r.admitted else ("No (PFD)" if not r.pfd_pass else "No")
        out.append(f"{short[r.case[0]]} & {r.lambda_class*1e6:g} & {100*r.DC:.0f} & {r.partial_months:g} & {r.full_years:g} & "
                   f"{100*(1-r.m_pfd):.1f} & {r.str:.4f} & {r.channel_R1y:.3f} & {r.cost/1e3:.3f} & {adm}" + r"\\")
    out += [r"\bottomrule", r"\end{tabular}"]
    write("counterfactual", "\n".join(out) + "\n")


def benchmarks():
    b = pd.read_csv(D / "benchmarks.csv")
    ideal = b[b.case.str.startswith("independent")]
    real = b[b.case.str.startswith("with")]
    out = [r"\begin{tabular}{@{}llrrrrr@{}}", r"\toprule",
           r" & & \multicolumn{3}{c}{Independent, perfect test} & \multicolumn{2}{c}{Common cause, imperfect test}\\",
           r"\cmidrule(lr){3-5}\cmidrule(l){6-7}",
           r"Vote & \makecell[l]{$\lambda$ ($10^{-6}\hr$),\\full test} & \makecell[r]{Exact\\average} & \makecell[r]{Model\\error (\%)} & "
           r"\makecell[r]{IEC\\error (\%)} & \makecell[r]{Model PFD} & \makecell[r]{Model /\\IEC}\\", r"\midrule"]
    for v in ("1oo2", "2oo3"):
        for r in ideal[ideal.architecture.eq(v)].itertuples():
            q = real[real.architecture.eq(v) & np.isclose(real.lambda_class, r.lambda_class) & real.full_years.eq(r.full_years)].iloc[0]
            out.append(f"{v} & {r.lambda_class*1e6:g}, {r.full_years:g} yr & {sci(r.exact_static)} & "
                       f"{100*(r.model_pfd_ind/r.exact_static-1):+.3f} & {100*(r.iec_61508_6/r.exact_static-1):+.2f} & "
                       f"{sci(q.model_pfd)} & {q.model_pfd/q.iec_61508_6:.2f}" + r"\\")
    out += [r"\bottomrule", r"\end{tabular}"]
    write("benchmarks", "\n".join(out) + "\n")


def structure():
    s = pd.read_csv(D / "structure_sensitivity.csv")
    out = [r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
           r" & \multicolumn{3}{c}{$p=10^{-3}$} & \multicolumn{3}{c}{$p=10^{-4}$}\\",
           r"\cmidrule(lr){2-4}\cmidrule(l){5-7}",
           r"Case & $W_0$ & \makecell[r]{Design\\first (\%)} & \makecell[r]{Operations\\first (\%)} & $W_0$ & "
           r"\makecell[r]{Design\\first (\%)} & \makecell[r]{Operations\\first (\%)}\\", r"\midrule"]
    labels = {"reference": "Reference (10\\% reserve, 30 yr, 4\\%)", "no reserve": "No PFD reserve",
              "20% reserve": "20\\% PFD reserve", "30% reserve": "30\\% PFD reserve",
              "20-year life": "20-year life", "40-year life": "40-year life",
              "undiscounted": "No discounting", "8% discount": "8\\% discount rate"}
    for case, label in labels.items():
        cells = []
        for p in (1e-3, 1e-4):
            r = s[s.case.eq(case) & np.isclose(s.target, p)].iloc[0]
            cells += [f"{r.W0/1e3:.3f}", f"{100*r.DOQ_premium:.2f}", f"{100*r.O_first_premium:.2f}"]
        out.append(label + " & " + " & ".join(cells) + r"\\")
    out += [r"\bottomrule", r"\end{tabular}"]
    write("structure", "\n".join(out) + "\n")


def band():
    path = D / "band_convergence.csv"
    if not path.exists():
        return
    b = pd.read_csv(path)
    out = [r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
           r"Target & \makecell[r]{Band\\width} & \makecell[r]{Re-screened\\options} & \makecell[r]{Coupled/additive\\range} & "
           r"Least-cost vote & \makecell[r]{$W_0$\\(kCU)} & \makecell[r]{Final\\premium (\%)}\\", r"\midrule"]
    for p in (1e-3, 1e-4, 1e-5):
        for r in b[np.isclose(b.target, p)].itertuples():
            rng = "--" if r.width == 0 else f"{r.ratio_min:.2f}--{r.ratio_max:.2f}"
            w = "none" if r.width == 0 else f"$\\pm${100*r.width:.0f}\\%"
            out.append(f"{TL[[1e-2,1e-3,1e-4,1e-5].index(p)]} & {w} & {r.rescreened:,} & {rng} & {r.least_vote} & "
                       f"{r.W0/1e3:.3f} & {r.final_pct:.2f}" + r"\\")
        out.append(r"\addlinespace")
    out = out[:-1] + [r"\bottomrule", r"\end{tabular}"]
    write("band", "\n".join(out) + "\n")


def toy():
    ty = pd.read_csv(D / "toy_case.csv")
    def s(x):
        m, e = f"{x:.2e}".split("e")
        return rf"${m}\times10^{{{int(e)}}}$"
    out = [r"\begin{tabular}{@{}llrrcc@{}}", r"\toprule",
           r"Hardware & Interval & Exact PFD & $\eta^2L^2$ & Admissible & \makecell{Costs\\$(D,O,Q)$}\\", r"\midrule"]
    for r in ty.itertuples():
        hw = r.hardware.replace("_", "_{") + "}"
        out.append(f"${hw}$ & {r.interval_months} mo & {s(r.exact)} & {s(r.leading)} & {'Yes' if r.admissible else 'No'} & "
                   f"$({r.design_cost},{r.operations_cost},{r.qualification_cost})$" + r"\\")
    out += [r"\bottomrule", r"\end{tabular}"]
    write("toy", "\n".join(out) + "\n")


if __name__ == "__main__":
    S.mkdir(exist_ok=True)
    for f in (funnel, matrix, competitors, margins, counterfactual, benchmarks, structure, band, toy):
        f()
