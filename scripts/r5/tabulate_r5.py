"""Tabulate the R5 results (r5_<law>_sil<k>.json) into CSV tables and a
markdown summary used by the report.

Usage: python tabulate_r5.py [folder]
"""
import json
import pathlib
import sys

import pandas as pd

F = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else pathlib.Path(__file__).resolve().parents[2] / "results" / "r5")
INST = ("development", "operations", "qualification")


def row(tag, law, sil, p):
    if p is None:
        return dict(case=tag, law=law, SIL=sil, architecture="none")
    return dict(case=tag, law=law, SIL=sil, architecture=p["arch"], rate_per_h=p["rate"], DC=p["DC"],
                CCF_control=p["CCF"], modular=p["modularity"], surveillance_m=p["surveillance_m"],
                partial_PTI_m=p["partial_PTI_m"], full_PTI_y=p["full_PTI_y"], workflow=p["workflow"],
                cost_kCU=round(p["cost"] / 1e3, 3), peak_pct=round(100 * p["peak"], 2),
                dev_pct=round(100 * p["B"][0], 2), ops_pct=round(100 * p["B"][1], 2), qual_pct=round(100 * p["B"][2], 2),
                worst_coupled=p.get("worst_coupled"), margin_pct=None if p.get("margin") is None else round(100 * p["margin"], 2),
                dev_hours=round(p["hours"][0]), ops_hours_yr=round(p["hours"][1], 1),
                qual_hours=round(p["hours"][2]), review_hours_yr=round(p["review_h"], 1))


sel, fam, games, devs = [], [], [], []
for law in ("quadratic", "exponential"):
    for sil in (3, 4):
        f = F / f"r5_{law}_sil{sil}.json"
        if not f.exists():
            continue
        r = json.load(open(f))
        for k in ("least_cost", "minimax"):
            if k in r:
                sel.append(row(k, law, sil, r[k]["profile"]) | dict(ranked_checked=r[k]["ranked_checked"]))
        for name, v in r.get("families", {}).items():
            fam.append(row(name, law, sil, v["profile"]))
        for k in ("design_first_manuscript", "operations_first_manuscript", "design_first_cost_first", "operations_first_cost_first"):
            if k in r:
                sel.append(row(k, law, sil, r[k]))
        for k in ("design_first_manuscript", "operations_first_manuscript"):
            b = r.get(f"bargain_{k}")
            if b is None:
                continue
            g = dict(law=law, SIL=sil, disagreement=k.replace("_manuscript", ""),
                     strict_without_transfers=b["strict_without_transfers"], prop1_candidates=b["prop1_candidates"],
                     strict_with_transfers=b["strict_with_transfers_admissible"], agreement="yes" if "agreement" in b else "no")
            if "agreement" in b:
                a = b["agreement"]
                g.update(arch=a["arch"], cost_kCU=round(a["cost"] / 1e3, 3), DC=a["DC"], modular=a["modularity"],
                         surveillance_m=a["surveillance_m"], partial_PTI_m=a["partial_PTI_m"],
                         transfer_dev=round(b["transfers"][0], 2), transfer_ops=round(b["transfers"][1], 2),
                         transfer_qual=round(b["transfers"][2], 2),
                         before=" / ".join(f"{100 * x:.2f}" for x in b["ref_B"]),
                         after=" / ".join(f"{100 * x:.2f}" for x in b["post_B"]), stable=b["stable"])
                for inst, v in b["deviations"].items():
                    best = v["best"]
                    devs.append(dict(law=law, SIL=sil, disagreement=g["disagreement"], institution=inst,
                                     improving_options=v["improving_options"],
                                     admissible_gain_pp=None if best is None else round(best["gain_pp"], 3),
                                     deviation=None if best is None else
                                     f"{best['profile']['arch']} D{best['profile']['D_id']} O{best['profile']['O_id']} Q{best['profile']['Q_id']}"
                                     f" (DC {best['profile']['DC']}, modular {best['profile']['modularity']})"))
            games.append(g)

for name, rows in (("r5_selections.csv", sel), ("r5_families_sil4.csv", fam), ("r5_games.csv", games), ("r5_deviations.csv", devs)):
    pd.DataFrame(rows).to_csv(F / name, index=False)
    print(f"--- {name}")
    if rows:
        print(pd.DataFrame(rows).to_string(index=False))
