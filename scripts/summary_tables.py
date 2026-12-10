"""Generate the budget, preference and coupled-summary LaTeX tables from stored outputs."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    return pd.read_csv(ROOT/"data"/(name+".csv"))


def table(filename, caption, label, fmt, header, rows):
    slash=chr(92)
    lines=[slash+"begin{table}[htbp]"+slash+"small"+slash+"centering",
           slash+f"caption{{{caption}}}"+slash+f"label{{{label}}}",
           slash+f"begin{{tabular}}{{@{{}}{fmt}@{{}}}}"+slash+"toprule",
           header+2*slash+slash+"midrule"]
    lines += [" & ".join(str(v) for v in row)+2*slash for row in rows]
    lines += [slash+"bottomrule"+slash+"end{tabular}"+slash+"end{table}"]
    (ROOT/"sections"/filename).write_text(chr(10).join(lines)+chr(10))


def main():
    b=read("exact_budget")
    table("budget_table.tex",
          "All changes in the selected binding-budget profile or the central peak burden through a 22\\% allowance at $p=10^{-3}$. The 0\\% row initialises the sweep.",
          "tab:exact", "rrrrr",
          r"Allowance (\%) & Threshold (kCU/yr) & Partial test (mo) & Sequential peak (\%) & Central peak (\%)",
          [(f"{x.allowance_pct:.4f}",f"{x.threshold_cu/1000:.3f}",f"{x.partial_months:g}",
            f"{x.peak_pct:.2f}",f"{x.central_pct:.2f}") for x in b.itertuples()])
    p=read("preferences")
    rows=[]
    for name,options in p.groupby("preference",sort=False):
        name=name.replace("%",r"\%")
        vals=options.set_index(["target","budget"])["premium_pct"]
        row=[name]+[f"{vals.loc[target,rule]:.2f}" for target in (.001,.0001)
                    for rule in ("final","binding")]
        rows.append(row)
    table("preference_table.tex",
          "Premium above least cost (\\%) under six departmental preference rules on the additive reference menu.",
          "tab:preferences","lrrrr",
          r"Preference & \multicolumn{2}{c}{$p=10^{-3}$} & \multicolumn{2}{c}{$p=10^{-4}$}\\& Final & Binding & Final & Binding",
          rows)
    band=read("coupled_bands")
    outcomes=read("coupled_outcomes").set_index("target")
    baseline=read("results_lookup").query("policy=='Final check'").set_index("target")
    table("coupled_summary.tex",
          "PFD boundary-band re-screen. The engineering and capacity gates other than PFD remain fixed. Profile counts include qualification. Outside the band the additive classification is retained.",
          "tab:rescreen","lrrrrrr",
          r"PFD target & Band options & Removed & Added & Admissible & \multicolumn{2}{c}{Final premium (\%)}\\&&&&& Additive & Hybrid",
          [(rf"$10^{{-{i}}}$",len(x),int((x.screen_pass&~x.coupled_pass).sum()),
            int((~x.screen_pass&x.coupled_pass).sum()),int(outcomes.loc[t,"profiles"]),
            f"{baseline.loc[t,'premium_pct']:.2f}",f"{outcomes.loc[t,'final_pct']:.2f}")
           for i,t in [(3,.001),(4,.0001),(5,.00001)] for x in [band[band.target.eq(t)]]])


if __name__=="__main__":
    main()
