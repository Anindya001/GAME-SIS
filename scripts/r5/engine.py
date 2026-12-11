"""R5 engine: coupled-admissible central selections, sequential disagreement
outcomes, Nash bargaining and unilateral-deviation stability for GAME-SIS.

Uses the collaborative-sil branch's own model (build_menu, feasible, costs,
cycle_pfd). Coupled admissibility of a physical configuration (a, d, o) is
decided lazily: a configuration is evaluated only when a game step needs it.

Admissible profile x = (a, d, o, q):
    G(x)   all non-PFD gates of collaborative_design.feasible (RAMS, resources,
           Route 1H eligibility, LCO), i.e. feasible(data, p=1.0, sil, '1H');
    C(a,d,o) worst coupled PFD over both variants and the nine parameter
           scenarios <= 0.9 p   (q does not enter the physics).
"""
import inspect
import os
import pickle
import sys
from multiprocessing import Pool

import numpy as np

R = os.environ.get("GAME_SIS_ROOT", str(__import__("pathlib").Path(__file__).resolve().parents[2]))
for sub in ("model/decision", "model/dependability", "scripts"):
    p = f"{R}/{sub}"
    if p not in sys.path:
        sys.path.insert(0, p)
import collaborative_design as cd  # noqa: E402
import physical_model as pm  # noqa: E402
import solve as s  # noqa: E402
from coupled import cycle_pfd  # noqa: E402

TOL = 1e-10
ORDER = [(True, 8), (False, 8)] + [(st, j) for j in range(9) if j != 8 for st in (True, False)]
NAMES = {}


# ----------------------------------------------------------------- menus
def exponential_costs(data):
    D, O, aa, nom, w, c0, g, lc = data
    src = inspect.getsource(s.costs).replace("180*r+170*r*r", "1040*np.expm1(r)/np.expm1(2.)").replace(
        "160*g+150*g*g", "(160*np.log10(3.5)+150*np.log10(3.5)**2)*np.expm1(3*g)/np.expm1(3*np.log10(3.5))")
    ns = dict(vars(s))
    exec(src, ns)
    out = {}
    for a in aa:            # same LCO charge as threshold.build_menu
        cc = ns["costs"](a, D, O, nom[a])
        charge = 250000 * nom[a][:, :, pm.MI["lco_entries"], None]
        cc["vals"] = cc["vals"].copy()
        cc["vals"][..., 1] += charge
        cc["W"] = cc["W"] + charge
        out[a] = cc
    return (D, O, aa, nom, w, out, g, lc)


def build():
    q = cd.build_menu(return_lco=True, extended=True)
    return {"quadratic": q, "exponential": exponential_costs(q)}


# ----------------------------------------------------------------- coupled oracle
_D = _O = None


def _init(D, O):
    global _D, _O
    _D, _O = D, O


def cycle_shared(a, d, o, sc_id, structural, Q, expcache, qfull=.99, he=1e-4):
    """coupled.cycle_pfd with the generator Q supplied and the interval
    exponentials shared through expcache (keyed by interval length). The
    arithmetic is otherwise line for line that of cycle_pfd."""
    from coupled import risk_rewards, restore
    from model import Y
    from scipy.linalg import expm
    n = a[1]
    size = len(Q)
    L, ts, tp, enh, fast, stock, on = o
    rewards = risk_rewards(a, on)
    nr = rewards.shape[1]
    aug = np.zeros((size + nr, size + nr))
    aug[:size, :size] = Q
    aug[:size, size:] = rewards

    def op(t):
        key = (t, on)
        if key not in expcache:
            mat = expm(aug * t)
            expcache[key] = (mat[:size, :size], mat[:size, size:])
        return expcache[key]
    periods = round(12 * L / ts)
    cycle_hours = L * Y
    p = np.zeros(size)
    p[0] = 1.
    for iteration in range(100):
        old = p.copy()
        loss = 0.
        for i in range(1, periods + 1):
            kind = 2 if i == periods else 1 if i % round(tp / ts) == 0 else 0
            dt = (.25 + .15 * enh, 1 + .5 * enh, 2 + enh)[kind]
            T, H = op(ts * Y / 12 - n * dt)
            loss += p @ H[:, 0]
            p = p @ T
            T, H = op(dt)
            for j in range(n):
                loss += p @ H[:, 1 + j]
                p = restore(p @ T, n, j, kind, qfull, he)
        mass = p.sum()
        assert abs(mass - 1) < 5e-10 and p.min() > -1e-12
        p /= mass
        if np.abs(p - old).sum() < 2e-12:
            break
    else:
        raise RuntimeError("periodic regime failed to converge")
    logic = 5e-8 if sc_id == 0 else 1e-7
    return float(logic + (1 - logic) * loss / cycle_hours)


def phys(o_row):
    return tuple(float(x) for x in o_row[3:])          # enhanced, fast repair, stock, online


def group_key(a, di, oi):
    """Configurations with one generator: same channel count, diversity, design row
    and (enhanced test, fast repair, stock). Vote k, modification b, online test and
    the test schedule do not enter the generator (checked by assertion)."""
    return (a[1], a[3], di, *(float(x) for x in _GO[oi][3:6]))


def stable_reward_expm(Q, R, t):
    """Transition and integrated rewards with stochastic semigroup squaring.

    Use the dense exponential when its transition block passes a row-mass
    test. For long/stiff intervals that fail, subdivide the interval and
    compose its stochastic transition and reward operators. Normalise only
    roundoff-size errors in probability rows; retain the independent
    cycle-level mass and nonnegativity assertions.
    """
    from scipy.linalg import expm
    import math
    n, nr = R.shape
    aug = np.zeros((n+nr,n+nr))
    aug[:n,:n] = Q
    aug[:n,n:] = R
    def blocks(h):
        m = expm(aug*h)
        return m[:n,:n], m[:n,n:]
    def check(P,H,h):
        return (np.isfinite(P).all() and np.isfinite(H).all()
                and np.max(np.abs(P.sum(1)-1)) < 1e-11
                and P.min() >= -1e-13
                and H.min() >= -1e-11*max(1.,h)
                and H.max() <= h*(1+1e-10)+1e-12)
    def clean(P,H,h):
        if not check(P,H,h):
            raise ArithmeticError("Invalid transition/reward operator at interval "+str(h))
        P=np.maximum(P,0)
        P/=P.sum(1,keepdims=True)
        return P,np.maximum(H,0)
    P,H=blocks(t)
    if check(P,H,t):
        return clean(P,H,t)
    # Avoid a large norm in the base exponential; semigroup composition
    # preserves the exact transition/reward relation in exact arithmetic.
    nsplit=max(1,math.ceil(math.log2(max(1.,float(np.max(-np.diag(Q)))*t/16.))))
    h=t/(2**nsplit)
    P,H=clean(*blocks(h),h)
    for _ in range(nsplit):
        H=H+P@H
        P=P@P
        h*=2
        P,H=clean(P,H,h)
    return P,H


def _evaluate_union(job):
    """Evaluate a generator group with one augmented exponential per interval,
    carrying the reward columns of every (vote, online) pair in the group."""
    from coupled import chain, risk_rewards, restore
    from model import SC, Y
    from scipy.linalg import expm
    gkey, members, thr = job                     # members: [(a, oi, known)]
    n, v, di = gkey[0], gkey[1], gkey[2]
    d = (*_D[di, :3], 0.)
    known = {(a, oi): dict(k) for a, oi, k in members}
    new = {(a, oi): {} for a, oi, _ in members}
    alive = list(known)
    for st, j in ORDER:
        if not alive:
            break
        need = [m for m in alive if (st, j) not in known[m]]
        if need:
            a0, o0 = need[0]
            Q = chain(a0, np.array(d), tuple(_O[o0]), SC[j], st, True)
            for a, oi in need[1:]:
                assert np.array_equal(chain(a, np.array(d), tuple(_O[oi]), SC[j], st, True), Q)
            cols, index = [], {}
            for a, oi in need:
                on = bool(_O[oi][6])
                if (a, on) in index:
                    continue
                R = risk_rewards(a, _O[oi][6])
                idx = []
                for c in range(R.shape[1]):
                    col = R[:, c].astype(float)
                    for t, ex in enumerate(cols):
                        if np.array_equal(ex, col):
                            idx.append(t)
                            break
                    else:
                        cols.append(col)
                        idx.append(len(cols) - 1)
                index[(a, on)] = idx
            size = len(Q)
            m = len(cols)
            aug = np.zeros((size + m, size + m))
            aug[:size, :size] = Q
            aug[:size, size:] = np.column_stack(cols)
            cache = {}

            def op(t):
                if t not in cache:
                    cache[t] = stable_reward_expm(Q, aug[:size,size:], t)
                return cache[t]
            for a, oi in need:
                L, ts, tp, enh, fast, stock, on = tuple(_O[oi])
                idx = index[(a, bool(on))]
                periods = round(12 * L / ts)
                p = np.zeros(size)
                p[0] = 1.
                for it in range(100):
                    old = p.copy()
                    loss = 0.
                    for i in range(1, periods + 1):
                        kind = 2 if i == periods else 1 if i % round(tp / ts) == 0 else 0
                        dt = (.25 + .15 * enh, 1 + .5 * enh, 2 + enh)[kind]
                        T, H = op(ts * Y / 12 - n * dt)
                        loss += p @ H[:, idx[0]]
                        p = p @ T
                        T, H = op(dt)
                        for jj in range(n):
                            loss += p @ H[:, idx[1 + jj]]
                            p = restore(p @ T, n, jj, kind, .99, 1e-4)
                    mass = p.sum()
                    assert abs(mass - 1) < 5e-10 and p.min() > -1e-12
                    p /= mass
                    if np.abs(p - old).sum() < 2e-12:
                        break
                else:
                    raise RuntimeError("periodic regime failed to converge")
                logic = 5e-8 if j == 0 else 1e-7
                val = float(logic + (1 - logic) * loss / (L * Y))
                known[(a, oi)][(st, j)] = val
                new[(a, oi)][(st, j)] = val
        alive = [mm for mm in alive if known[mm][(st, j)] <= thr]
    return {(a, di, oi): vals for (a, oi), vals in new.items()}


def _evaluate(job):
    """One group (a, d, physical part of o): evaluate (struct, scenario) pairs in
    ORDER for every member until its value exceeds thr."""
    from coupled import chain
    from model import SC
    (a, di), members, thr = job
    d = (*_D[di, :3], 0.)
    new = {oi: {} for oi, _ in members}
    known = {oi: dict(k) for oi, k in members}
    alive = [oi for oi, _ in members]
    for st, j in ORDER:
        if not alive:
            break
        need = [oi for oi in alive if (st, j) not in known[oi]]
        if need:
            Q = chain(a, np.array(d), tuple(_O[need[0]]), SC[j], st, True)
            cache = {}
            for oi in need:
                o = tuple(_O[oi])
                Qo = chain(a, np.array(d), o, SC[j], st, True)
                assert np.array_equal(Qo, Q)          # generator independent of the test schedule
                v = cycle_shared(a, d, o, j, st, Q, cache)
                known[oi][(st, j)] = v
                new[oi][(st, j)] = v
        alive = [oi for oi in alive if known[oi][(st, j)] <= thr]
    return (a, di), new


_GO = None


class Oracle:
    def __init__(self, D, O, path, workers=2):
        global _GO
        _GO = O
        self.path = path
        self.cache = pickle.load(open(path, "rb")) if os.path.exists(path) else {}
        self.pool = Pool(workers, initializer=_init, initargs=(D, O))
        self.calls = 0
        self.dirty = 0
        self.siblings = {}          # group_key -> set of gated (a, di, oi), filled by Domain

    def _status(self, key, thr):
        vals = self.cache.get(key, {})
        if any(v > thr for v in vals.values()):
            return False
        if len(vals) == len(ORDER):
            return True
        return None

    def check(self, keys, thr):
        """Return {key: bool} for a list of physical configurations."""
        todo = [k for k in dict.fromkeys(keys) if self._status(k, thr) is None]
        if todo:
            groups = {}
            for a, di, oi in todo:
                groups.setdefault(group_key(a, di, oi), set()).add((a, di, oi))
            for g in (groups if thr < 5e-5 else []):   # complete touched groups speculatively (SIL 4 threshold only)
                for k in self.siblings.get(g, ()):
                    if self._status(k, thr) is None:
                        groups[g].add(k)
            groups = {g: [(a, oi, self.cache.get((a, di, oi), {})) for a, di, oi in sorted(ks, key=str)]
                      for g, ks in groups.items()}
            jobs = [(g, members, thr) for g, members in groups.items()]
            for new in self.pool.imap_unordered(_evaluate_union, jobs, chunksize=1):
                for key, vals in new.items():
                    self.cache.setdefault(key, {}).update(vals)
                    self.calls += len(vals)
                    self.dirty += 1
                if self.dirty >= 2000:
                    self.save()
            if self.dirty >= 200:
                self.save()
        return {k: self._status(k, thr) for k in keys}

    def worst(self, key):
        vals = self.cache[key]
        assert len(vals) == len(ORDER)
        return max(vals.values()), max(v for (st, j), v in vals.items() if st), max(v for (st, j), v in vals.items() if not st)

    def save(self):
        tmp = self.path + ".tmp"
        pickle.dump(self.cache, open(tmp, "wb"))
        os.replace(tmp, self.path)
        self.dirty = 0


# ----------------------------------------------------------------- domain
class Domain:
    """Gated profiles of one (effort law, SIL) case, with lazy coupled checks."""

    def __init__(self, data, sil, p, oracle, route="1H"):
        self.data, self.sil, self.p, self.oracle = data, sil, p, oracle
        self.thr = .9 * p
        fs, c = cd.feasible(data, 1.0, sil, route)
        self.fs = {a: f for a, f in fs.items() if f.any()}
        self.c = c
        self.D, self.O = data[0], data[1]
        for a, f in self.fs.items():
            for di, oi in {(int(i[0]), int(i[1])) for i in np.argwhere(f)}:
                oracle.siblings.setdefault(group_key(a, di, oi), set()).add((a, di, oi))

    def ok(self, a, i):
        return self.oracle.check([(a, i[0], i[1])], self.thr)[(a, i[0], i[1])]

    def leaves(self, a):
        return np.argwhere(self.fs[a])

    # first passing profile in a given order -------------------------------
    def first_passing(self, items, chunk=400):
        """items: list of (sortkey, a, (d, o, q)) already sorted. Returns (item, checked)."""
        seen = 0
        pos = 0
        while pos < len(items):
            block = []
            keys = []
            j = pos
            while j < len(items) and len(set(keys)) < chunk:
                _, a, i = items[j]
                keys.append((a, i[0], i[1]))
                block.append(items[j])
                j += 1
            res = self.oracle.check(keys, self.thr)
            for it, k in zip(block, keys):
                seen += 1
                if res[k]:
                    return it, seen
            pos = j
        return None, seen

    def ranked(self, key, cap=None):
        items = []
        for a, f in self.fs.items():
            cc = self.c[a]
            for i in np.argwhere(f):
                i = tuple(int(x) for x in i)
                if cap is not None and cc["W"][i] > cap + 1e-7:
                    continue
                items.append((key(cc, i), a, i))
        items.sort(key=lambda z: z[0])
        return items

    def least_cost(self):
        it, n = self.first_passing(self.ranked(lambda cc, i: (cc["W"][i], cc["peak"][i], cc["bsum"][i])))
        return it, n

    def minimax(self, w0):
        it, n = self.first_passing(self.ranked(lambda cc, i: (cc["peak"][i], cc["bsum"][i], cc["W"][i]), cap=1.1 * w0))
        return it, n

    # lazy backward induction ---------------------------------------------
    def _induce(self, a, order):
        """Backward induction of game_checks.backwards on G & C, evaluated lazily.
        Each player minimises (B_i, J_i, own action index) given the history."""
        cc = self.c[a]
        f = self.fs[a]
        B, V = cc["B"], cc["vals"]

        def solve(stage, fixed):
            if stage == 3:
                i = (fixed[0], fixed[1], fixed[2])
                return i if self.ok(a, i) else None
            player = order[stage]
            # candidate actions with any gated leaf under this history
            sl = [slice(None)] * 3
            for pl, v in fixed.items():
                sl[pl] = v
            sub = f[tuple(sl)]
            if not sub.any():
                return None
            cands = []
            free = [ax for ax in range(3) if ax not in fixed]
            for act in np.unique(np.argwhere(sub)[:, free.index(player)]):
                s2 = list(sl)
                s2[player] = int(act)
                m = f[tuple(s2)]
                bb = np.where(m, B[tuple(s2)][..., player], np.inf)
                vv = np.where(m, V[tuple(s2)][..., player], np.inf)
                lb_b = bb.min()
                lb_v = vv[bb <= lb_b + 0].min()
                cands.append(((lb_b, lb_v, int(act)), int(act)))
            cands.sort()
            best = None
            for lb, act in cands:
                if best is not None and lb > best[0]:
                    break
                fx = dict(fixed)
                fx[player] = act
                leaf = solve(stage + 1, fx)
                if leaf is None:
                    continue
                val = (B[leaf][player], V[leaf][player], act)
                if best is None or val < best[0]:
                    best = (val, leaf)
            return None if best is None else best[1]

        return solve(0, {})

    def sequential(self, order, owner="manuscript"):
        res = []
        for a in self.fs:
            cc = self.c[a]
            f = self.fs[a]
            if owner == "manuscript":
                lbkey = (np.where(f, cc["peak"], np.inf).min(),)
            else:
                lbkey = (np.where(f, cc["W"], np.inf).min(),)
            res.append((lbkey, a))
        res.sort(key=lambda z: z[0])
        best = None
        for lb, a in res:
            if best is not None and lb[0] > best[0][0] + 1e-12:
                break
            leaf = self._induce(a, order)
            if leaf is None:
                continue
            cc = self.c[a]
            key = (cc["peak"][leaf], cc["bsum"][leaf], cc["W"][leaf]) if owner == "manuscript" else (cc["W"][leaf], cc["peak"][leaf])
            key = key + (list(self.fs).index(a),)
            if best is None or key < best[0]:
                best = (key, a, leaf)
        return None if best is None else (best[1], best[2])

    # bargaining ----------------------------------------------------------
    def bargain(self, ref, cap, count_all=True):
        """Equal-weight Nash product with money-only transfers (Proposition 1 filter).
        Returns (solution, n_candidates, n_admissible_strict)."""
        cands = []
        for a, f in self.fs.items():
            cc = self.c[a]
            ix = np.argwhere(f)
            if not len(ix):
                continue
            t = tuple(ix.T)
            floor = cc["floor"][t]
            W = cc["W"][t]
            head = ref - floor
            slack = ref @ cap - W
            strict = (head > TOL).all(1) & (slack > TOL)
            if not strict.any():
                continue
            h = np.maximum(head, 0) * cap
            avail = np.minimum(np.maximum(slack, 0), h.sum(1))
            x, y, z = np.sort(h, axis=1).T
            tt = np.where(avail <= 3 * x, avail / 3, np.where(avail <= x + 2 * y, (avail - x) / 2, avail - x - y))
            g = np.minimum(h, tt[:, None]) / cap
            prod = np.prod(g, axis=1)
            for k in np.flatnonzero(strict):
                cands.append((-prod[k], a, tuple(int(v) for v in ix[k]), g[k]))
        cands.sort(key=lambda z: z[0])
        if count_all:
            keys = [(a, i[0], i[1]) for _, a, i, _ in cands]
            status = self.oracle.check(keys, self.thr) if keys else {}
            good = [c for c, k in zip(cands, keys) if status[k]]
            ngood = len(good)
        else:                                   # walk to the first admissible candidate only
            it, seen = self.first_passing([(c[0], c[1], c[2]) for c in cands])
            good = [] if it is None else [next(c for c in cands if c[1] == it[1] and c[2] == it[2])]
            ngood = None if it is None else f"first admissible at rank {seen}"
        if not good:
            return None, len(cands), 0
        negp, a, i, g = good[0]
        cc = self.c[a]
        net = cap * (ref - g)
        net *= cc["W"][i] / net.sum()
        post = np.maximum(net / cap, cc["floor"][i])
        return dict(a=a, i=i, nash=-negp, net=net, post=post, transfers=net - cc["vals"][i]), len(cands), ngood

    def deviations(self, sol, cap):
        """Best admissible unilateral deviation of each institution, others and transfers fixed."""
        a, i, t = sol["a"], sol["i"], sol["transfers"]
        cc = self.c[a]
        f = self.fs[a]
        out = {}
        for pl in range(3):
            post = sol["post"][pl]
            opts = []
            for act in range(f.shape[pl]):
                j = list(i)
                j[pl] = act
                j = tuple(j)
                if act == i[pl] or not f[j]:
                    continue
                money = cc["vals"][j] + t
                if (money < -1e-9).any():
                    continue
                b = max(money[pl] / cap[pl], cc["floor"][j][pl])
                if b < post - 1e-9:
                    opts.append((b, act, j))
            opts.sort()
            best = None
            for b, act, j in opts:
                if self.ok(a, j):
                    best = (b, act, j)
                    break
            out[pl] = (post, best, len(opts))
        return out
