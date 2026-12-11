"""Check the union-reward shared evaluation against coupled.cycle_pfd and time it."""
import sys, time, numpy as np
import pathlib as _pl
HERE = _pl.Path(__file__).resolve().parent
OUT = HERE.parents[1] / "results" / "r5"
sys.path.insert(0, str(HERE))
import engine as E
from threshold import build_menu
D, O, aa, nom, w, c, g = build_menu(extended=True)
E._init(D, O); E._GO = O
rng = np.random.default_rng(5)
worst = 0.0; n = 0
for nv in [(4, 0), (4, 1), (3, 0)]:
    archs = [a for a in aa if a[1] == nv[0] and a[3] == nv[1]]
    di = int(rng.integers(len(D)))
    key = tuple(float(x) for x in O[int(rng.integers(len(O)))][3:6])
    os_ = [oi for oi in range(len(O)) if tuple(float(x) for x in O[oi][3:6]) == key]
    members = [(a, oi, {}) for a in archs for oi in os_]
    t = time.time()
    new = E._evaluate_union(((nv[0], nv[1], di, *key), members, 1.0))
    tg = time.time() - t
    sample = [members[i] for i in rng.choice(len(members), 3, replace=False)]
    for a, oi, _ in sample:
        for (st, j), v in new[(a, di, oi)].items():
            ref = E.cycle_pfd.__wrapped__(a, (*D[di, :3], 0.), tuple(O[oi]), j, .99, 1e-4, st, True)
            worst = max(worst, abs(v - ref) / ref); n += 1
    print(f"n={nv[0]} diverse={nv[1]}: {len(members)} configurations x 18 evaluations in {tg:.1f} s ({tg/len(members):.2f} s per configuration)")
print(f"max relative difference vs cycle_pfd over {n} values: {worst:.2e}")
