"""Turns an independent sizing search into the list of distinct designs to analyze in nTop.

For every case, requirement floor and margin (coverage) level, the lightest refined design of the search is taken (kind "independent" in
sizing_all.csv); identical designs across settings become one entry that lists its settings (selected_for). Entries are ordered by case name, then
by the lowest floor and the highest margin level they were selected for, and numbered from FIRST_INDEX.
usage: build_designs.py SEARCH_DIR [--first FIRST_INDEX] [--out FILE]     (SEARCH_DIR holds sizing_all.csv; as used for the paper: designs_final.json,
       indices from 216026. Without --out the list is only compared with designs_final.json)"""
import json, os, sys
import numpy as np
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
from common import LAYOUT, PLANFORM, STRESS, T_MIN, THICKNESS, load_cases  # noqa: E402
from ntop_inputs import entry  # noqa: E402

MULT = [f"m_{t}" for t in THICKNESS]; NAMES = PLANFORM + MULT + LAYOUT
PRED = ["mass_kg_mean", "payload_volume_m3_mean", "fuel_volume_m3_mean", "p_feasible", "ood_ratio", "max_upper_mpa", "ld"] + \
       [f"{t}_mean" for t in STRESS] + [f"{t}_upper" for t in STRESS]
FIRST = int(sys.argv[sys.argv.index("--first") + 1]) if "--first" in sys.argv else 216026
OUT = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None

cases = load_cases()
c = pd.read_csv(os.path.join(sys.argv[1], "sizing_all.csv")); c = c[(c.kind == "independent") & (c.floor > 0)]; assert set(c.case) <= set(cases), set(c.case) - set(cases)
opt = c.sort_values("mass_kg_mean").groupby(["case", "floor", "coverage"], as_index=False).head(1).sort_values(["case", "floor", "coverage"]).reset_index(drop=True)
opt["key"] = [tuple(np.round(r, 9)) for r in opt[NAMES].to_numpy(float)]
designs = []
for (name, key), x in opt.groupby(["case", "key"], sort=False):
    x0 = x.iloc[0]; vals = dict(zip(THICKNESS, x0[MULT].to_numpy(float) * T_MIN)); vals.update({n: x0[n] for n in LAYOUT})
    designs.append(entry(cases[name], vals, "optimum", planform={p: float(x0[p]) for p in PLANFORM}, floor=float(x.floor.min()), coverage=float(x.coverage.max()), seed=int(x0.seed),
                         selected_for=[dict(floor=float(f), coverage=float(v), seed=int(s)) for f, v, s in x[["floor", "coverage", "seed"]].to_numpy()],
                         variables={n: float(x0[n]) for n in NAMES}, predicted={p: float(x0[p]) for p in PRED}, wave=2, sizing="independent"))
designs.sort(key=lambda e: (e["case"], e["floor"], e["coverage"]))
for i, e in enumerate(designs, FIRST):
    e["index"] = i
off = [e for e in designs if len({round(e["variables"][m], 4) for m in MULT}) > 1]
print(f"{len(opt)} floor x margin optima collapse to {len(designs)} distinct designs; {len(off)} have unequal sizing multiples")
for e in designs:
    v = e["variables"]
    print(e["index"], e["case"], f"floor {e['floor']} margin {e['coverage']}", f"predicted {e['predicted']['mass_kg_mean']:.1f} kg", "multiples " + " ".join(f"{v[m]:.2f}" for m in MULT),
          f"C1 {e['C1_mm']:.0f} L/D {e['predicted']['ld']:.2f} support {e['predicted']['ood_ratio']:.2f}", f"for {len(e['selected_for'])} settings")
if OUT:
    json.dump(designs, open(os.path.join(HERE, OUT), "w"), indent=1)
else:
    ref = {e["index"]: e for e in json.load(open(os.path.join(HERE, "designs_final.json")))}
    same = len(ref) == len(designs) and all(e["index"] in ref and e["selected_for"] == ref[e["index"]]["selected_for"] and
                                            np.allclose([e["variables"][n] for n in NAMES], [ref[e["index"]]["variables"][n] for n in NAMES], rtol=1e-9, atol=1e-12) for e in designs)
    print("the same designs and settings as designs_final.json" if same else "DIFFERS from designs_final.json")
