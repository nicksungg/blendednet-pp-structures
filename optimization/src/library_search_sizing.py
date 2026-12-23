"""Independent sizing search: the search of the paper. It extends library_search.py by searching the five sizing variables one by one instead of
through a common scale k. Sizing is in multiples of the lower bounds T_MIN on the same 0.02 grid from 1.00 to 3.00, held as integer steps g
(multiple = 1 + 0.02 g).
For each case and library planform, every layout (seen on the planform plus 512 Sobol, as in library_search.py) is crossed with a sizing set: the 101
common scales, every proper subset of the five variables raised together to 1.2, 1.4, ... 3.0 with the others at 1, and 256 Sobol points of the grid.
Thickness-window rule: a candidate is robustly feasible only if the stress screen (four bounds, classifier, data support) also passes with every sizing
variable 0.02 and 0.04 lower, never below 1. On the common scale this is the rule of library_search.py.
For each coverage and floor the lightest robustly feasible candidate is then refined by coordinate descent: one sizing variable at a time is lowered by
0.02, 0.1 or 0.4 for as long as the design stays robustly feasible, meets the floor and gets lighter (planform and layout fixed).
Writes OUT/sizing_all.csv, one row per (case, shape, coverage, floor, kind): kind "independent" is the refined design, kind "common" the lightest on the
common scale. OUT/<case>/sizing_cov<level>/candidates.csv holds the independent rows that meet a floor.
usage: OMP_NUM_THREADS=1 library_search_sizing.py BUNDLE OUT_DIR [N_WORKERS]   (LIB_LIMIT=n runs only the first n tasks; LIB_SEED as in library_search.py;
       LIB_CASES=a,b keeps those cases; a case's own planform is also searched for that case where the library lacks it, unless LIB_OWN=0)"""
import itertools, os, sys, time
from multiprocessing import Pool
import joblib
import numpy as np
import pandas as pd
from scipy.stats import qmc
from common import FLOORS, LAYOUT, LIMIT_MPA, PLANFORM, STRESS, T_MIN, THICKNESS, design_frame, load_cases, load_data
from ld import ld_batch
from library_search import K, LEVELS, sobol_layouts

MULT = [f"m_{t}" for t in THICKNESS]
STEPS = (1, 5, 20)  # coordinate-descent moves, in grid steps of 0.02
bundle_path, out = sys.argv[1], sys.argv[2]; workers = int(sys.argv[3]) if len(sys.argv) > 3 else 12
SEED = int(os.environ.get("LIB_SEED", 42))


def mult(g):
    """Sizing multiples of T_MIN for integer grid steps g."""
    return np.round(1.0 + 0.02 * np.asarray(g), 4)


def sizing_set(n=256, seed=43):
    """Grid steps (rows x 5) of the sizing set, and how many leading rows are the common scales (in K's order)."""
    common = np.repeat(np.arange(len(K))[:, None], 5, axis=1)
    subsets = [np.where(np.isin(np.arange(5), a), s, 0) for r in range(1, 5) for a in itertools.combinations(range(5), r) for s in range(10, len(K), 10)]
    sob = np.floor(qmc.Sobol(d=5, scramble=True, seed=seed).random(n) * len(K)).clip(0, len(K) - 1).astype(int)
    return np.vstack([common, subsets, sob]), len(common)


def predict(case, g, lay):
    """Predictions, stress bounds per coverage level, and the stress screen (rows x levels) for sizing steps g (n x 5) and layouts lay (n x 6)."""
    f = design_frame(case, np.column_stack([np.ones(len(g)), lay])); f[THICKNESS] = mult(g) * T_MIN
    p, ub = B.predict_levels(f.to_numpy(float), LEVELS)
    gate = (p["p_feasible"] >= 0.8) & (p["ood_ratio"] <= 1.0)
    return p, ub, np.column_stack([(ub[lv] <= LIMIT_MPA).all(1) & gate for lv in LEVELS])


def thinner(key, n):
    return (key[0], *(max(v - n, 0) for v in key[1:]))


class Window:
    """The thickness-window rule for one case and shape. A design is a key (layout row, 5 sizing steps); screens are cached."""

    def __init__(self, case, layouts):
        self.case, self.layouts, self.cache = case, layouts, {}

    def screen(self, keys):
        new = [k for k in dict.fromkeys(keys) if k not in self.cache]
        if new:
            p, _, ok = predict(self.case, np.array([k[1:] for k in new]), self.layouts[[k[0] for k in new]])
            for j, k in enumerate(new):
                self.cache[k] = (ok[j], float(p["mass_kg_mean"][j]), float(p["payload_volume_m3_mean"][j]), float(p["fuel_volume_m3_mean"][j]))
        return [self.cache[k] for k in keys]

    def robust(self, keys):
        """Per key: (screen passes at the design and at both thinner neighbours, per coverage level), mass, payload volume, fuel volume."""
        self.screen([x for k in keys for x in (k, thinner(k, 1), thinner(k, 2))])
        return [(self.cache[k][0] & self.cache[thinner(k, 1)][0] & self.cache[thinner(k, 2)][0], *self.cache[k][1:]) for k in keys]

    def first(self, rows, key, j):
        """The first of the pool rows (lightest first; key(row) is its design) that is robustly feasible at coverage level j, or None."""
        a, n = 0, 16
        while a < len(rows):
            keys = [key(i) for i in rows[a:a + n]]; hit = [k for k, r in zip(keys, self.robust(keys)) if r[0][j]]
            if hit:
                return hit[0]
            a += n; n *= 2
        return None

    def descend(self, cur, ref):
        """Coordinate descent on the sizing steps of cur {(level index, floor): key}; returns the refined keys and the number of moves taken."""
        cur = dict(cur); moves = dict.fromkeys(cur, 0); active = set(cur)
        while active:
            trial = {c: list(dict.fromkeys((cur[c][0], *(max(v - s, 0) if d == i else v for d, v in enumerate(cur[c][1:])))
                                           for i in range(5) for s in STEPS if cur[c][1 + i] > 0)) for c in active}
            self.robust([k for t in trial.values() for k in t])
            for c, t in trial.items():
                (j, fl), best = c, self.robust([cur[c]])[0][1]; pick = None
                for k, (ok, mass, vp, vf) in zip(t, self.robust(t)):
                    if ok[j] and vp >= fl * ref["payload_volume_m3"] and vf >= fl * ref["fuel_volume_m3"] and mass < best:
                        pick, best = k, mass
                if pick is None:
                    active.discard(c)
                else:
                    cur[c] = pick; moves[c] += 1
        return cur, moves


def job(task):
    name, shape, planform, layouts = task
    t0 = time.time(); case = dict(CASES[name], planform=planform); ref = case["reference"]; nl = len(layouts)
    g = np.repeat(Z, nl, axis=0); li = np.tile(np.arange(nl), len(Z))  # sizing-major rows, as library_search.py's are k-major
    p, _, ok = predict(case, g, layouts[li])
    mass, vp, vf = p["mass_kg_mean"], p["payload_volume_m3_mean"], p["fuel_volume_m3_mean"]
    ld = float(ld_batch(case, pd.DataFrame([planform]))[0]); ld_ref = LD_REF[name]
    order = np.argsort(mass, kind="stable"); common = np.arange(len(g)) < NC * nl; key = lambda i: (int(li[i]), *map(int, g[i]))
    cand = {}
    for j in range(len(LEVELS)):
        for fl in [0.0] + [fl for fl in FLOORS if ld >= fl * ld_ref]:  # floor 0: lightest regardless of requirements, for the payload-mass front
            meets = ok[:, j] & (vp >= fl * ref["payload_volume_m3"]) & (vf >= fl * ref["fuel_volume_m3"])
            for kind, m in (("common", meets & common), ("independent", meets)):
                cand[(j, fl, kind)] = order[m[order]]
    win = Window(case, layouts); win.robust([key(i) for c in cand.values() for i in c[:16]])
    start = {c: win.first(rows, key, c[0]) for c, rows in cand.items()}
    best, moves = win.descend({c[:2]: k for c, k in start.items() if c[2] == "independent" and k is not None}, ref)
    chosen = [(j, fl, "common", k, k, 0) for (j, fl, kind), k in start.items() if kind == "common" and k is not None] + \
             [(j, fl, "independent", k, start[(j, fl, "independent")], moves[(j, fl)]) for (j, fl), k in best.items()]
    if not chosen:
        return None, f"{name} {shape[:8]} {len(g)} rows {time.time() - t0:.0f} s"
    keys = [c[3] for c in chosen]; gk = np.array([k[1:] for k in keys]); lay = layouts[[k[0] for k in keys]]
    q, ub, _ = predict(case, gk, lay); rows = []
    for i, (j, fl, kind, k, k0, n) in enumerate(chosen):
        u = ub[LEVELS[j]][i]; m = mult(gk[i])
        rows.append(dict(zip(LAYOUT, lay[i]), **dict(zip(MULT, m)), k=m[0] if (m == m[0]).all() else np.nan, **{c: planform[c] for c in PLANFORM}, case=name, shape_key=shape,
                         ld=ld, **{c: q[c][i] for c in ("mass_kg_mean", "payload_volume_m3_mean", "fuel_volume_m3_mean", "p_feasible", "ood_ratio")},
                         **{f"{t}_mean": q[f"{t}_mean"][i] for t in STRESS}, coverage=LEVELS[j], max_upper_mpa=u.max(), governing_component=STRESS[u.argmax()],
                         **{f"{t}_upper": u[a] for a, t in enumerate(STRESS)}, floor=fl, kind=kind, start_mass_kg=win.cache[k0][1], descent_moves=n))
    return pd.DataFrame(rows), f"{name} {shape[:8]} {len(g)} rows, {len(win.cache)} window screens {time.time() - t0:.0f} s"


def init():
    global B, CASES, LD_REF, Z, NC
    B = joblib.load(bundle_path); B.set_jobs(1); CASES = load_cases()
    LD_REF = {n: float(ld_batch(c, pd.DataFrame([c["planform"]]))[0]) for n, c in CASES.items()}
    Z, NC = sizing_set(seed=SEED + 1); assert (mult(Z[:NC, 0]) == K).all()


if __name__ == "__main__":
    d = load_data(); cases = [c for c in load_cases() if c in os.environ.get("LIB_CASES", c).split(",")]
    sh = d.groupby("shape_key").agg(mach_max=("mach", "max"), umax=("u_area20", "max"))
    lib = sh[(sh.mach_max >= 0.45) & (sh.umax >= 0.5)].index.tolist()  # the library of library_search.py
    sob = sobol_layouts(seed=SEED); tasks = []
    for shape in lib:
        rows = d[d.shape_key == shape]; planform = {c: float(rows[c].iloc[0]) for c in PLANFORM}
        layouts = np.unique(np.vstack([rows[LAYOUT].to_numpy(float), sob]), axis=0)
        tasks += [(name, shape, planform, layouts) for name in cases]
    own = [n for n in cases if load_cases()[n]["shape_key"] not in lib] if os.environ.get("LIB_OWN", "1") == "1" else []
    for name in own:  # a case's own planform is searched for that case where the library lacks it
        shape = load_cases()[name]["shape_key"]; rows = d[d.shape_key == shape]; planform = {c: float(rows[c].iloc[0]) for c in PLANFORM}
        tasks.append((name, shape, planform, np.unique(np.vstack([rows[LAYOUT].to_numpy(float), sob]), axis=0)))
    print(f"{len(lib)} library shapes, {len(tasks)} case x shape tasks ({len(own)} on a case's own planform outside the library: {own}), {workers} workers, "
          f"Sobol seed {SEED}, {len(sizing_set()[0])} sizing points per layout", flush=True)
    assert os.environ.get("OMP_NUM_THREADS") == "1", "run with OMP_NUM_THREADS=1: each worker is single-threaded"
    tasks = tasks[:int(os.environ.get("LIB_LIMIT", len(tasks)))]
    res = []
    with Pool(workers, initializer=init) as pool:
        for r, msg in pool.imap_unordered(job, tasks):
            print(msg, flush=True)
            if r is not None:
                res.append(r)
    r = pd.concat(res, ignore_index=True).assign(seed=0 if SEED == 42 else SEED, robust_feasible=True, source="library")
    os.makedirs(out, exist_ok=True); r.to_csv(os.path.join(out, "sizing_all.csv"), index=False)
    for (name, lv), x in r[(r.floor > 0) & (r.kind == "independent")].groupby(["case", "coverage"]):
        dd = os.path.join(out, name, f"sizing_cov{lv}"); os.makedirs(dd, exist_ok=True); x.to_csv(os.path.join(dd, "candidates.csv"), index=False)
    a = r[r.floor > 0].pivot_table(index=["case", "shape_key", "coverage", "floor"], columns="kind", values="mass_kg_mean", aggfunc="first")
    print("done:", len(r), "rows;", r[(r.floor > 0) & (r.kind == "independent")].groupby("case").shape_key.nunique().to_dict(), "shapes meet some floor per case;",
          f"independent lighter than common in {int((a.independent < a.common - 1e-9).sum())} of {int(a.common.notna().sum())} shape settings, new in {int(a.common.isna().sum())}", flush=True)
