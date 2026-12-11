"""Check that the lazy backward induction in engine.Domain reproduces
game_checks.backwards exactly when the coupled oracle is replaced by the
additive PFD screen (both effort laws, SIL 3 and SIL 4, all three-player orders,
every architecture)."""
import itertools
import sys

import numpy as np

import pathlib as _pl
HERE = _pl.Path(__file__).resolve().parent
OUT = HERE.parents[1] / "results" / "r5"
sys.path.insert(0, str(HERE))
import engine as E  # noqa: E402
from compute_physics import SM  # noqa: E402
from game_checks import backwards  # noqa: E402

menus = E.build()
n = ok = 0
for law, data in menus.items():
    D, O, aa, nom, w, c0, g, lc = data
    for sil, p in ((3, 1e-4), (4, 1e-5)):
        dom = E.Domain.__new__(E.Domain)
        dom.data, dom.sil, dom.p, dom.thr = data, sil, p, .9 * p
        fs, c = E.cd.feasible(data, 1.0, sil, "1H")
        dom.fs = {a: f for a, f in fs.items() if f.any()}
        dom.c = c
        dom.ok = lambda a, i, w=w, p=p: bool(w[a][i[0], i[1], SM["pfd"]] <= .9 * p)
        for order in itertools.permutations(range(3)):
            for a, f in dom.fs.items():
                add = f & (w[a][:, :, SM["pfd"], None] <= .9 * p)
                ref = tuple(int(x) for x in backwards(add, c[a], order)) if add.any() else None
                got = dom._induce(a, order)
                got = None if got is None else tuple(int(x) for x in got)
                n += 1
                ok += ref == got
                if ref != got:
                    print("MISMATCH", law, sil, order, E.pm.name(a), ref, got)
print(f"lazy induction matches game_checks.backwards in {ok}/{n} cases")
