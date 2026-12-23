# Inverse design: surrogate, calibrated stress bounds and planform-library search

The method of the paper: find the lightest airframe for a flight condition, subject to the stress allowable in each of four components and to
floors on payload volume, fuel volume and lift-to-drag ratio, by searching planform, structural layout and five independently sized structural
dimensions with a surrogate, and then analyzing every optimum in nTop.

## Files

| Path | What it does |
|---|---|
| `src/common.py` | Column names, the allowable (335.33 MPa), sizing lower bounds, requirement floors, `load_data()` for the released table, and the design-grouped split. |
| `src/surrogate.py` | The ensemble (histogram gradient boosting and extremely randomized trees) for mass, two volumes and four component stresses; the conformal stress upper bound per component; the feasibility classifier; the data-support test. |
| `src/train.py` | Fits the ensemble on the design-grouped 70/15/15 split and writes `bundle.joblib` and `report.json` (errors on the held-out test, bound coverage). |
| `src/calibrate_shape.py` | Replaces the bundle's calibration scores with out-of-planform scores (5-fold cross-fitting over planforms, rows at Mach >= 0.40). |
| `src/library_search_sizing.py` | The search of the paper: every library planform x (layouts seen on it + 512 Sobol layouts) x 657 sizing points in which the five sizing dimensions vary independently, with the thickness-window rule and a coordinate descent on the sizing. |
| `src/library_search.py` | The same search restricted to one common sizing scale. `library_search_sizing.py` takes its sizing grid and layout sampling from here. |
| `src/ld.py`, `vendor/ld_surrogate/` | Lift-to-drag ratio from planform and flight condition (an MLP fitted to BlendedNet++ force coefficients; unmodified copy, hashes in `SHA256SUMS`). |
| `cases.json` | The five benchmark cases of the paper, in its order (cases 1 to 5): planform, flight condition and reference design. |
| `case_selection/` | The selection of the five cases: the candidate cells with their primary and backup candidates and the rule (`cases_spread_candidates.json`), and the final set with the run index of each reference repeat (`cases_spread.json`). The paper's supplement gives the rule in full. |
| `verification/build_designs.py` | Turns a search into the list of distinct designs to analyze in nTop. |
| `verification/designs_final.json`, `designs_controls.json` | The design lists of the paper: the 31 distinct optima, and the five reference designs for their repeat analyses. |
| `verification/results.csv` | The nTop result of every design in those lists. |
| `tests/` | Unit checks of the table and its split, the cases, the variable mapping, the sizing set and the conformal quantile. |

## The cases

| Case | Name in `cases.json` | Mach | Altitude, km | Angle of attack, deg | Reference run | Reference mass, kg | Reference utilization |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | `case18_real` | 0.50 | 0.00 | 3.0 | 210236 | 54.8 | 0.73 |
| 2 | `case29_band` | 0.41 | 2.44 | 8.8 | 205549 | 100.2 | 0.70 |
| 3 | `case23_band` | 0.33 | 7.39 | 4.7 | 1023 | 68.3 | 0.13 |
| 4 | `case31_band` | 0.25 | 6.16 | 7.6 | 205676 | 62.5 | 0.02 |
| 5 | `case26_band` | 0.16 | 10.55 | 5.5 | 205668 | 110.2 | 0.01 |

Each reference is the lightest recorded run of its planform at the case's flight condition within the allowable. It is a recorded dataset design
with a sampled layout, not an optimized baseline, and all five are at the lower sizing bounds. In cases 3 to 5 the stress is far below the
allowable (13, 2 and 1% of it for the references), so the stress constraint does not bind there.

## Reproducing the paper's model and search

Python 3.12 with `requirements.txt`. Run from `optimization/src`. `RUN` is any output folder.

```bash
python -m pytest -q ../tests
python train.py RUN/train                                                       # about 20 s
python calibrate_shape.py RUN/train/bundle.joblib RUN/bundle_shapecal.joblib    # about 30 s
OMP_NUM_THREADS=1 python library_search_sizing.py RUN/bundle_shapecal.joblib RUN/library 28   # about an hour with 28 workers (763 tasks)
cd ../verification && python build_designs.py RUN/library                       # compares the result with designs_final.json
```

Run one fit or search at a time: the fits use every core.

Checked from a clean clone, in a new environment installed from `requirements.txt`, against the paper's run:
- `train.py` reproduces the paper's split, ensemble weights, bound coverage and classifier figures exactly and its test errors to 12 significant
  digits (a median mass error of 1.178% and a spar stress error of 11.271% on the held-out test of 2,051 runs).
- `calibrate_shape.py` reproduces the planform-aware margins to 1e-14 (at the 0.95 level: spar x1.84, skin x2.95, ribs x1.67, center body x1.92,
  from 3,051 scores on 601 planforms).
- A partial `library_search_sizing.py` run (`LIB_LIMIT=20`, the first 20 case-planform tasks) returns the same 510 rows as the paper's search,
  to 1e-12. The full search was not rerun from this folder.
- `build_designs.py` on the paper's search returns the 31 designs and their settings of `designs_final.json`.

This level of agreement depends on reading the CSV with exact float parsing (`load_data` does this) and on the library versions in `requirements.txt`.
The paper's two trained bundles are attached to the release `model-20261118`; `../model/README.md` describes them and how to download and check them.
The paper's search output and the outcome of each search setting are in `../results/`.

## What the search returns

`library_search_sizing.py` writes `sizing_all.csv` and one `candidates.csv` per case and margin level. Each row is the lightest robustly feasible
design on one planform for one case, margin (`coverage`) level and requirement floor: the planform, the five sizing multiples `m_*` of the lower
bounds, the six layout variables, the predicted mass and volumes, the per-component stress means and upper bounds, the classifier probability and
the data-support ratio. Rows of kind `independent` are the search result; rows of kind `common` are the lightest design on a common sizing scale.

A candidate is feasible when all four stress upper bounds are below the allowable, the classifier gives at least 0.8, and the data-support ratio is
at most 1. It is robustly feasible when the same planform and layout are also feasible with every sizing multiple 0.02 and 0.04 lower (never below 1).

## Outcome of the paper's search

125 settings (5 cases x 5 floors x 5 margin levels) select 31 distinct designs. In nTop, 26 were analyzed and 5 crashed in the solver. Per setting,
107 are verified, 3 exceed the stress allowable (one design, utilization 1.15), 6 miss a volume floor and 9 are analysis failures. The lightest
verified designs at floor 0.90 are 3.5, 23.9, 12.7, 44.0 and 24.9% lighter than the references of cases 1 to 5 (`../optimized_designs/`).

## Verifying a design in nTop

A design from `designs_final.json` becomes an nTop input file with the names in `verification/ntop_inputs.py`; ready-made files for the reference
designs and the optima within the stress allowable are in `../optimized_designs/ntop_inputs/`. Analyze one with `../ntop_pipeline/run_design.py` and compare
`labels.json` with the constraints: `u_area20 <= 1`, and payload and fuel volume at least the floor times the reference design's (`cases.json`).
