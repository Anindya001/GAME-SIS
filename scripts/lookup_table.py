"""Typeset the exact policy lookup as a native LaTeX table."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
data = pd.read_csv(ROOT/"data"/"results_lookup.csv")
policies = ["Least cost","Central minimax","Final check","Binding cap"]
targets = sorted(data.target.unique(),reverse=True)


def cell(row):
    if pd.isna(row.cost):
        return "No profile"
    bold = r"\bfseries " if row.status=="Over 10%" else ""
    return (r"\shortstack{" + bold +
            f"{row.architecture}, {row.cost/1000:.2f}" + r"\\" +
            f"{row.partial_months:g} mo / {row.full_years:g} yr" + r"\\" +
            (f"+{row.premium_pct:.2f}" + r"\%") + "}")


lines = [
    r"\begin{table}[htbp]\centering\small",
    r"\caption{Policy lookup by PFD target. Cells give vote and cost in kCU/year, partial and full test intervals, and the premium over the least-cost profile in the column. Bold identifies the proposal that exceeds the final 10\% allowance.}\label{figlookup}",
    r"\begin{tabular}{@{}lccccc@{}}\toprule",
    "Rule & " + " & ".join(rf"$10^{{-{i}}}$" for i in range(2,7)) + r"\\\midrule",
]
for policy in policies:
    rows=data[data.policy.eq(policy)].set_index("target")
    lines.append(policy+" & "+" & ".join(cell(rows.loc[t]) for t in targets)+ r"\\[3pt]")
lines += [r"\bottomrule\end{tabular}\end{table}"]
(ROOT/"sections"/"lookup_table.tex").write_text("\n".join(lines)+"\n")
