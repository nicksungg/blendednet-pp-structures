"""Prints Tables 3, 4 and 5 of the paper from the files in this folder, row by row as in the paper's LaTeX source.

Table 3: surrogate error on the held out test (surrogate/test_predictions.csv).
Table 4: FE outcome of the 125 search settings by margin level (verification/settings.csv).
Table 5: lightest verified design of each case at a requirement floor of 0.90 (verification/designs.csv), against the case references of
../optimization/cases.json and their repeat analyses in ../optimization/verification/results.csv. The lightest verified designs at every floor are
recomputed from verification/designs.csv and checked against verification/lightest_verified.csv.
usage: python paper_tables.py"""
import json, os
from collections import Counter
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); OPT = os.path.join(os.path.dirname(HERE), "optimization")
read = lambda *p: pd.read_csv(os.path.join(*p), float_precision="round_trip")
cases = {c["name"]: c for c in json.load(open(os.path.join(OPT, "cases.json")))}; SET = list(cases)  # paper order: cases 1 to 5
FLOORS = [0.80, 0.85, 0.90, 0.95, 0.97]

# ---- Table 3: median and 90th percentile of the relative error, and the mean absolute error
NAMES = {"mass_kg": "Airframe mass, kg", "payload_volume_m3": "Payload volume, m$^3$", "fuel_volume_m3": "Fuel volume, m$^3$", "stress_spar_r20_mpa": "Spar stress, MPa",
         "stress_skin_r20_mpa": "Skin stress, MPa", "stress_ribs_r20_mpa": "Rib stress, MPa", "stress_fuselage_r20_mpa": "Center body stress, MPa"}
a = read(HERE, "surrogate", "test_predictions.csv"); pc = lambda v: f"{v:.1f}" if v >= 0.05 else "$<$0.1"
print(f"Table 3 ({len(a)} held out test runs on {a.shape_key.nunique()} planforms): output & median, % & 90th pct., % & MAE")
for c, name in NAMES.items():
    y, m = a[c].to_numpy(), a[c + "_pred"].to_numpy(); e = np.abs(m - y); rel = e / np.maximum(np.abs(y), 1e-9)
    print(f"{name} & {pc(100 * np.median(rel))} & {pc(100 * np.quantile(rel, 0.9))} & " + (f"{e.mean():.3f}" if "volume" in c else f"{e.mean():.1f}") + " \\\\")

# ---- Table 4: outcome per margin level; the pass rate leaves out analysis failures, bounds held counts analyzed settings
s = read(HERE, "verification", "settings.csv")
print("\nTable 4: margin level & settings & verified & stress violated & volume floor missed & analysis failure & pass rate, % & bounds held")
for lv in sorted(s.coverage.unique()) + [None]:
    x = s if lv is None else s[s.coverage == lv]; k = Counter(x.outcome); h = x.bounds_held.dropna().astype(str) == "True"
    print(("\\hline All" if lv is None else f"{lv:g}") + f" & {len(x)} & {k['pass']} & {k['stress']} & {k['volume']} & {k['failure']} & "
          f"{100 * k['pass'] / (k['pass'] + k['stress'] + k['volume']):.0f} & {int(h.sum())} of {len(h)} \\\\")

# ---- Table 5: verified = FE utilization <= 1 and FE volumes and surrogate L/D at least the floor times the reference's
D = read(HERE, "verification", "designs.csv"); an = D[(D.state == "analyzed") & (D.u <= 1)]
fe = read(OPT, "verification", "results.csv"); repeat = fe[fe.role == "control"].set_index("case").fe_u
front, best = [], {}
for name in SET:
    ref = cases[name]["reference"]; x = an[an.case == name]
    for fl in FLOORS:
        y = x[(x.vp >= fl * ref["payload_volume_m3"]) & (x.vf >= fl * ref["fuel_volume_m3"]) & (x.ld >= fl * x.ld_ref)]
        if len(y):
            b = y.loc[y.mass.idxmin()]; front.append((name, fl, int(b.run)))
            if fl == 0.90:
                best[name] = b
F = read(HERE, "verification", "lightest_verified.csv")
assert front == list(zip(F.case, F.floor, F.run)), "verification/designs.csv and lightest_verified.csv disagree"
print("\nTable 5: case & reference mass, kg & recorded u & repeat u & mass, kg & change, % & u & Vp & Vf & L/D (relative to the reference) & chord, m & span, m & "
      "wing ribs / center body spars / center body ribs")
for i, name in enumerate(SET, 1):
    ref = cases[name]["reference"]; b = best[name]
    print(f"{i} & {ref['mass_kg']:.1f} & {ref['u']:.2f} & {repeat[name]:.2f} & {b.mass:.1f} & ${100 * (b.mass / ref['mass_kg'] - 1):+.1f}$ & {b.u:.2f} & "
          f"{b.vp / ref['payload_volume_m3']:.2f} & {b.vf / ref['fuel_volume_m3']:.2f} & {b.ld / b.ld_ref:.2f} & {b.C1_mm / 1000:.2f} & {b.span_m:.2f} & "
          f"{int(b.n_of_ribs)} / {int(b.n_of_fuselage_spars)} / {int(b.n_of_fuselage_ribs)} \\\\")
