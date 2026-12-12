# GAME-SIS v1.0

The computational study compares voted architectures and test schedules under departmental participation and individual change requests. All inputs are synthetic. The coefficients are illustrative, with no plant calibration. OpenAI ChatGPT assisted with implementation and testing.

## Run the study

Use a writable copy and Python 3.12 with assertions enabled. From the repository root run

    cd v1
    python -m pip install -r requirements.txt
    python run.py > calculation.log

The last command regenerates all counts for the incumbent table and minimum-gain table (Tables 8 and 9 in the article, formerly Tables 9 and 10), the comparisons in Section 7.2, the backward induction and the plots. To read the supplied tables without a full rerun use

    python run.py --prepare
    python counts.py

The compressed records include the scenario values, physical classification, original results and targeted checks. The programme verifies the archive checksum, extracts these records and generates the engineering arrays from the parent model at 127eceb. Repeated runs replace generated results. The original study scripts outside v1 are retained for the upstream model. Use the commands above for the current study. The standalone computational ZIP includes the prebuilt engineering arrays, so it also runs without Git. On systems without a C++ compiler all decision checks and plots still use the supplied CTMC values. Reproduction.log records a decision-stage rerun.

## Reading the records

* Plans have four zero-based indices for architecture, development, operations and qualification. Architecture includes modification and diversity. A vote comparison uses just the two voting numbers.
* results/switch_counts.csv, review_starts.csv and review_grid.csv report reference comparisons and both orderings at the same 13,122 unweighted settings. Each incumbent counts once. The 387 ordered moves in review_edges.csv are not independent incumbents.
* results/paired_margins.csv contains the gain thresholds. At 0.001 allocation divide the counts for each law and the common selection by 2,187. The 1e-12 row implements strict gain.
* results/worked_switch.csv and validate12.py check Pareto efficiency and individual savings. The code checks physical and capacity eligibility before applying strict gain and regret tests.
* checks.py produces four records in r13_checks. A1 distinguishes exact stability, tolerance 0.005 and no stability test. A2 identifies every attaining off-path comparison and perturbs each separately. A3 enumerates feasible development-first rivals and records blockers in the order D, O, Q. A4 groups changes by effort law, allocation and plan pair.
* The decision analysis uses indifference tolerance 1e-12 and relative capacity tolerance 1e-10. The full arrays are compared before rounding for display. Estimation errors, tolerances and the 240-hour break-even value are study assumptions or their consequences.
* For the optional physical rerun on Linux run the following from v1 after preparation. This operation is computationally expensive. It uses the checked-in driver and upstream generator. No plant records are required.

    export GAME_SIS_ROOT="$(git rev-parse --show-toplevel)"
    export OPENBLAS_NUM_THREADS=1
    g++ -O3 -std=c++17 -fPIC -shared propagate.cpp -o propagate.so
    python rebuild.py
    python extend.py
    python reproduce.py --figures
    python checks.py
    python counts.py
    python dense.py
    python crosscheck.py

Use reproduce.py after a physical rerun because run.py would restore the archived scenarios.
