"""Check engine.Domain.bargain against the branch's agreement() on the additive
domain (extended menu, Route 1H, quadratic law, design-first disagreement)."""
import sys

import numpy as np

import pathlib as _pl
HERE = _pl.Path(__file__).resolve().parent
OUT = HERE.parents[1] / "results" / "r5"
sys.path.insert(0, str(HERE))
import engine as E  # noqa: E402
from compute_physics import SM  # noqa: E402

data = E.build()["quadratic"]
D, O, aa, nom, w, c0, g, lc = data
res = []
for sil, p in ((3, 1e-4), (4, 1e-5)):
    class Additive:
        def check(self, keys, thr, p=p):
            return {k: bool(w[k[0]][k[1], k[2], SM["pfd"]] <= .9 * p) for k in keys}
    dom = E.Domain.__new__(E.Domain)
    dom.data, dom.sil, dom.p, dom.thr, dom.oracle = data, sil, p, .9 * p, Additive()
    fs, c = E.cd.feasible(data, 1.0, sil, "1H")
    dom.fs = {a: f for a, f in fs.items() if f.any()}
    dom.c = c
    fadd, cadd = E.cd.feasible(data, p, sil, "1H")
    dd = E.cd.delegated(fadd, cadd, (0, 1, 2))
    ref = cadd[dd[0]]["B"][dd[1]]
    cnt, best = E.cd.agreement(fadd, cadd, ref, E.cd.CAP)
    sol, ncand, ngood = dom.bargain(ref, np.asarray(E.cd.CAP, float))
    if best is None:
        ok = sol is None
        print(f"SIL{sil}: branch finds no agreement; engine {'agrees' if ok else 'DISAGREES'}")
    else:
        ok = (sol is not None and sol["a"] == best[1] and tuple(sol["i"]) == tuple(int(x) for x in best[2])
              and np.allclose(sol["post"], best[4]) and np.isclose(sol["nash"], best[0]) and ngood == cnt[2])
        print(f"SIL{sil}: branch {E.pm.name(best[1])} nash {best[0]:.6e} strict {cnt[2]}; engine "
              f"{E.pm.name(sol['a'])} nash {sol['nash']:.6e} strict {ngood} -> {'match' if ok else 'MISMATCH'}")
    res.append(ok)
print(f"{sum(res)}/{len(res)} bargaining cases match")
