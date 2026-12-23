"""Planform-library search. For each case, high-load library planform and margin (coverage) level, the structure is enumerated:
every layout seen on that shape plus 512 Sobol layouts, each at k = 1.00 to 3.00 in steps of 0.02. Writes the lightest robustly feasible design per
(case, shape, coverage), after the thickness-window rule (a design must also be feasible at k - 0.02 and k - 0.04), and, for each floor, the lightest one meeting payload, fuel and L/D >= floor x the case reference's.
Output is laid out like a grid run (OUT/<case>/library_cov<level>/candidates.csv), so validation/build_designs.py --shape can read it.
usage: OMP_NUM_THREADS=1 library_search.py BUNDLE OUT_DIR [N_WORKERS]   (LIB_LIMIT=n runs only the first n tasks, for testing;
       LIB_SEED=n draws the 512 Sobol layouts with seed n, default 42, and is written to the seed column, 0 for the default)"""
import os, sys, time
from multiprocessing import Pool
import joblib
import numpy as np
import pandas as pd
from scipy.stats import qmc
from common import FLOORS, FUSELAGE_RIBS, LAYOUT, LIMIT_MPA, PLANFORM, STRESS, design_frame, load_cases, load_data
from ld import ld_batch

LEVELS = [0.50, 0.80, 0.90, 0.95, 0.975]
K = np.round(np.arange(1.0, 3.0001, 0.02), 4)
NAMES = PLANFORM + ["k"] + LAYOUT
bundle_path, out = sys.argv[1], sys.argv[2]; workers = int(sys.argv[3]) if len(sys.argv) > 3 else 12
SEED = int(os.environ.get("LIB_SEED", 42))


def sobol_layouts(n=512, seed=42):
    u = qmc.Sobol(d=6, scramble=True, seed=seed).random(n)
    return np.column_stack([np.floor(3 + u[:, 0] * 12).clip(3, 14), 0.25 + u[:, 1] * 0.10, 0.55 + u[:, 2] * 0.20, 0.01 + u[:, 3] * 0.04,
                            np.floor(3 + u[:, 4] * 10).clip(3, 12), np.array(FUSELAGE_RIBS)[np.floor(u[:, 5] * 5).clip(0, 4).astype(int)]])


def job(task):
    name, shape, planform, layouts = task
    t0 = time.time(); case = dict(CASES[name], planform=planform); ref = case["reference"]
    x = np.column_stack([np.repeat(K, len(layouts)), np.tile(layouts, (len(K), 1))])
    p, ub = B.predict_levels(design_frame(case, x).to_numpy(float), LEVELS)
    ld = float(ld_batch(case, pd.DataFrame([planform]))[0]); ld_ref = LD_REF[name]
    base = pd.DataFrame(x, columns=["k"] + LAYOUT).assign(**{c: planform[c] for c in PLANFORM}, case=name, shape_key=shape, ld=ld,
                                                         **{c: p[c] for c in ("mass_kg_mean", "payload_volume_m3_mean", "fuel_volume_m3_mean", "p_feasible", "ood_ratio")},
                                                         **{f"{t}_mean": p[f"{t}_mean"] for t in STRESS})
    rows = []
    for lv in LEVELS:
        u = ub[lv]; ok = (u <= LIMIT_MPA).all(1) & (p["p_feasible"] >= 0.8) & (p["ood_ratio"] <= 1.0)
        # Thickness-window rule: rows are k-major, so k - 0.02 and k - 0.04 are 1 and 2 blocks of len(layouts) earlier.
        n = len(layouts); okk = ok.reshape(len(K), n); rob = okk.copy()
        rob[1:] &= okk[:-1]; rob[2:] &= okk[:-2]; ok = rob.reshape(-1)
        r = base.assign(coverage=lv, max_upper_mpa=u.max(1), governing_component=np.array(STRESS)[u.argmax(1)], **{f"{t}_upper": u[:, j] for j, t in enumerate(STRESS)})
        f = r[ok]
        if not len(f):
            continue
        rows.append(f.nsmallest(1, "mass_kg_mean").assign(floor=0.0))  # lightest regardless of requirements, for the payload-mass front
        for fl in FLOORS:
            g = f[(f.payload_volume_m3_mean >= fl * ref["payload_volume_m3"]) & (f.fuel_volume_m3_mean >= fl * ref["fuel_volume_m3"])]
            if len(g) and ld >= fl * ld_ref:
                rows.append(g.nsmallest(1, "mass_kg_mean").assign(floor=fl))
    return pd.concat(rows) if rows else None, f"{name} {shape[:8]} {len(x)} rows {time.time() - t0:.0f} s"


def init():
    global B, CASES, LD_REF
    B = joblib.load(bundle_path); B.set_jobs(1); CASES = load_cases()
    LD_REF = {n: float(ld_batch(c, pd.DataFrame([c["planform"]]))[0]) for n, c in CASES.items()}


if __name__ == "__main__":
    d = load_data(); cases = load_cases()
    sh = d.groupby("shape_key").agg(mach_max=("mach", "max"), umax=("u_area20", "max"))
    lib = sh[(sh.mach_max >= 0.45) & (sh.umax >= 0.5)].index.tolist()
    sob = sobol_layouts(seed=SEED); tasks = []
    for shape in lib:
        rows = d[d.shape_key == shape]; planform = {c: float(rows[c].iloc[0]) for c in PLANFORM}
        layouts = np.unique(np.vstack([rows[LAYOUT].to_numpy(float), sob]), axis=0)
        tasks += [(name, shape, planform, layouts) for name in cases]
    print(f"{len(lib)} library shapes, {len(tasks)} case x shape tasks, {workers} workers, Sobol layout seed {SEED}", flush=True)
    assert os.environ.get("OMP_NUM_THREADS") == "1", "run with OMP_NUM_THREADS=1: each worker is single-threaded"
    tasks = tasks[:int(os.environ.get("LIB_LIMIT", len(tasks)))]
    res = []
    with Pool(workers, initializer=init) as pool:
        for r, msg in pool.imap_unordered(job, tasks):
            print(msg, flush=True)
            if r is not None:
                res.append(r)
    r = pd.concat(res, ignore_index=True).assign(seed=0 if SEED == 42 else SEED, robust_feasible=True, source="library")
    os.makedirs(out, exist_ok=True); r.to_csv(os.path.join(out, "library_all.csv"), index=False)
    for (name, lv), x in r[r.floor > 0].groupby(["case", "coverage"]):
        dd = os.path.join(out, name, f"library_cov{lv}"); os.makedirs(dd, exist_ok=True); x.to_csv(os.path.join(dd, "candidates.csv"), index=False)
    print("done:", len(r), "rows;", r[r.floor > 0].groupby("case").shape_key.nunique().to_dict(), "shapes meet some floor per case", flush=True)
