"""Rebuild every numerical result, table and figure of the paper and compare them with the reference files."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import pandas as pd

ROOT = Path(__file__).resolve().parent
NUMERICAL_OUTPUTS = (
    "threshold", "decisions", "sensitivity", "worked_case_ctmc",
    "orders", "gne", "budget_response", "deviations", "worked_limits", "results_lookup",
    "shapley", "coalitions", "tie_counts", "tie_outcomes", "near_limit_counts",
    "exact_budget", "joint_cost", "preferences", "preferences_coupled",
)
# Outputs of scripts/extended_analyses.py.
EXTENDED_OUTPUTS = (
    "architecture_funnel", "architecture_competitors", "alternative_objectives", "rams_margins",
    "counterfactual", "physical_tradeoff", "qualification_activity", "benchmarks",
    "structure_sensitivity", "toy_case", "central_tradeoff", "designfirst_schedules",
)
EXTENDED_TABLES = ("funnel", "matrix", "competitors", "margins", "counterfactual", "benchmarks",
                   "structure", "band", "toy")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--tight-band",action="store_true",help="Also rerun the coupled near-limit batch.")
    parser.add_argument("--coupled-bands",action="store_true",help="Rebuild all three coupled PFD bands.")
    parser.add_argument("--workers",type=int,default=1,help="Workers for the coupled band calculation.")
    parser.add_argument("--joint",action="store_true",help="Rerun the 64-point joint sensitivity study (about 15 min).")
    parser.add_argument("--wide-bands",action="store_true",help="Rerun the +/-10..50% coupled band convergence (about 15 min per worker).")
    options=parser.parse_args()
    scripts=["threshold", "sensitivity", "paired_check", "game_checks", "ress_checks",
             "global_cost", "preferences", "narrative_figures", "lookup_table"]
    names=list(NUMERICAL_OUTPUTS)
    if options.tight_band:
        scripts.append("tight_validation")
        names.extend(["tight_band_ctmc","tight_band_outcomes"])
    archives=("coupled_bands", "coupled_outcomes", "tight_band_ctmc", "joint_sensitivity",
              "coupled_bands_wide", "band_convergence")
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        study = work / "model"
        paper = work / "paper"
        shutil.copytree(ROOT / "scripts", paper / "scripts")
        (paper / "data").mkdir()
        (paper / "figures").mkdir()
        (paper / "sections").mkdir()
        for group in ("dependability", "decision"):
            shutil.copytree(ROOT / "model" / group, study / group)
        for evidence in sorted((ROOT / "data").glob("screening_*.csv")):
            shutil.copyfile(evidence, paper / "data" / evidence.name)

        for name in archives:
            file = name+".csv"
            shutil.copyfile(ROOT/"data"/file,paper/"data"/file)
        if options.coupled_bands:
            scripts.insert(scripts.index("preferences"),"coupled_bands")
            names.extend(archives[:2])
        scripts.append("summary_tables")
        scripts.append("extended_analyses")
        names.extend(EXTENDED_OUTPUTS)
        if options.joint:
            names.append("joint_sensitivity")
        if options.wide_bands:
            scripts.append("band_convergence")
            names.extend(["coupled_bands_wide", "band_convergence"])
        scripts.extend(["extended_tables", "make_ress_figures"])

        environment = dict(os.environ)
        environment.update(
            OPENBLAS_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
            MPLBACKEND="Agg",
            PYTHONPATH=os.pathsep.join([str(paper / "scripts")] + [str(study / name) for name in ("dependability", "decision")]),
        )
        for script in scripts:
            print(f"Running {script}.py", flush=True)
            args=(["--workers",str(options.workers)] if script in ("coupled_bands","band_convergence")
                  else ["--joint","64"] if script=="extended_analyses" and options.joint
                  else [str(paper),str(paper/"figures")] if script=="make_ress_figures" else [])
            subprocess.run(
                [sys.executable, str(paper / "scripts" / f"{script}.py"),*args],
                cwd=paper, env=environment, check=True,
            )

        for name in names:
            filename = name + ".csv"
            expected = pd.read_csv(ROOT / "data" / filename)
            actual = pd.read_csv(paper / "data" / filename)
            pd.testing.assert_frame_equal(actual, expected, rtol=1e-9, atol=1e-14)
            print(f"Matched {len(actual)} rows of {filename}")
        for name in ("lookup_table","budget_table","preference_table","coupled_summary"):
            table=Path("sections")/(name+".tex")
            if (paper / table).read_text(encoding="utf-8") != (ROOT / table).read_text(encoding="utf-8"):
                raise ValueError(f"Regenerated table differs from its reference: {table.name}")
            print(f"Matched {table.name}")
        for name in EXTENDED_TABLES:
            table=Path("sections")/f"ext_{name}.tex"
            if (paper / table).read_text(encoding="utf-8") != (ROOT / table).read_text(encoding="utf-8"):
                raise ValueError(f"Regenerated table differs from its reference: {table.name}")
            print(f"Matched {table.name}")
        destination = ROOT / "reproduced"
        shutil.copytree(paper / "data", destination / "data", dirs_exist_ok=True)
        shutil.copytree(paper / "figures", destination / "figures", dirs_exist_ok=True)
        shutil.copytree(paper / "sections", destination / "sections", dirs_exist_ok=True)
        print(f"Recreated CSVs, figures and LaTeX tables in {destination}")


if __name__ == "__main__":
    main()
