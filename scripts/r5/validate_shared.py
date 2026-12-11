"""Check that the shared-exponential evaluation equals coupled.cycle_pfd exactly."""
import sys, time, numpy as np
import pathlib as _pl
HERE = _pl.Path(__file__).resolve().parent
OUT = HERE.parents[1] / "results" / "r5"
sys.path.insert(0, str(HERE))
import engine as E
from threshold import build_menu
D, O, aa, nom, w, c, g = build_menu(extended=True)
E._init(D, O)
rng = np.random.default_rng(3)
worst = 0.0; n = 0
for a in [(2, 3, 0, 0), (2, 4, 0, 0), (2, 4, 1, 1), (2, 3, 0, 1), (3, 4, 0, 0)]:
    di = int(rng.integers(len(D)))
    ph = E.phys(O[int(rng.integers(len(O)))])
    members = [oi for oi in range(len(O)) if E.phys(O[oi]) == ph][:6]
    t = time.time()
    _, new = E._evaluate(((a, di), [(oi, {}) for oi in members], 1.0))   # thr=1: evaluate everything
    tg = time.time() - t
    t = time.time()
    for oi in members[:2]:
        for (st, j), v in new[oi].items():
            ref = E.cycle_pfd.__wrapped__(a, (*D[di, :3], 0.), tuple(O[oi]), j, .99, 1e-4, st, True)
            worst = max(worst, abs(v - ref) / ref); n += 1
    print(E.pm.name(a), f"group of {len(members)} x 18 evaluations: {tg:.1f} s (shared); 2 x 18 unshared: {time.time()-t:.1f} s")
print(f"max relative difference shared vs cycle_pfd over {n} values: {worst:.2e}")
