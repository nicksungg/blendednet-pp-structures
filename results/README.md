# Results

The files behind the results of the paper (Sec. IV and the supplement), copied unchanged from the paper's final run and from the tables that the
paper's scripts wrote from it. `python results/paper_tables.py` prints Tables 3, 4 and 5 of the paper from these files.

## In numbers

- Surrogate, on the 2,051 held-out test runs (387 planforms): median error 1.2% for airframe mass, at most 0.1% for both volumes, and 11 to 23% for
  the four component stresses.
- Search: 125 settings (5 cases x 5 requirement floors x 5 margin levels) select 31 distinct designs. In nTop, 107 settings are verified, 3 exceed
  the stress allowable (all three select the same design), 6 miss a volume floor and 9 fail in the analysis (5 designs).
- At a requirement floor of 0.90, the lightest verified designs are 3.5, 23.9, 12.7, 44.0 and 24.9% lighter than the references of cases 1 to 5.
  The references are recorded dataset designs, not optimized baselines.

![Mass of the lightest verified design relative to its case reference at each requirement floor](figures/lightest_verified.png)

*Mass of the lightest verified design relative to its case reference at each requirement floor (Fig. 5 of the paper). FE stress and volumes are
checked; the lift-to-drag requirement uses the surrogate's prediction.*

![Surrogate predictions against FE on the held-out test, and coverage of the stress upper bounds](figures/surrogate_test.png)

*The surrogate on the held-out test (Fig. 3): predicted against FE mass and two component stresses, and the fraction of test labels below the
predicted stress upper bound at each margin level (with the calibration split's margins). Parity axes are logarithmic.*

## Files

| Paper | File | Contents |
|---|---|---|
| Table 3, Figs. 3 and S6 | `surrogate/test_predictions.csv` | One row per held-out test run: FE labels, ensemble predictions of the seven outputs (`<output>_pred`), stress upper bounds at five margin levels with the calibration split's margins (`<stress>_upper_<level>`), classifier probability, data-support ratio, and whether the planform has training runs. |
| | `surrogate/accuracy.json` | The numbers of Table 3 and the coverage of Fig. 3. |
| Sec. III.B | `surrogate/calibration_report.json` | The stress margins per margin level and component, as log factors: `base` from the calibration split, `shape` from 3,051 out-of-planform scores on 601 planforms (the margins of the search). |
| Sec. IV.C | `surrogate/stress_diagnostic.json` | The numbers of the two stress underprediction cases discussed under constraint violations. |
| Sec. IV.B, Fig. S5 | `search/sizing_all.csv` | Every row the search returned (17,920): the lightest robustly feasible design on each library planform for each case, margin level (`coverage`) and requirement floor. Rows of `kind` `independent` are the paper's search; rows of `kind` `common` keep one sizing scale. The columns are described in `../optimization/README.md`. |
| | `search/summary.json` | The counts quoted in Sec. IV.B. |
| Table 4 | `verification/settings.csv` | The 125 settings: the selected design (`index`), its predicted and FE mass, the FE outcome (`pass`, `stress`, `volume` or `failure`), and whether all four FE stresses stayed within their predicted bounds (`bounds_held`). |
| Fig. 4 | `verification/designs.csv` | The 31 distinct designs: inputs, predictions and FE results. |
| Table 5, Fig. 5 | `verification/lightest_verified.csv` | The lightest verified design of each case at each requirement floor. |
| | `verification/summary.json` | The counts and values quoted in Sec. IV.C and IV.D. |
| Sec. IV.E, Fig. S9, Table S2 | `mesh_study/runs.csv`, `mesh_study/pairs.csv` | The skin mesh grading study: its 18 runs, and for six configurations the change of each response between the dataset grading (growth rate 1.10) and the finest grading (1.01), in percent. |
| | `figures/` | Figs. 3, 4, 5, S5, S6 and S9 of the paper. |

The nTop result of every verification run, including the five reference repeats, is in `../optimization/verification/results.csv`. The designs are
in `../optimized_designs/` as nTop input files, with one figure per case of the reference and the lightest verified design (as in Figs. 6, S7 and S8).

## Other figures

![FE checks of the analyzed designs: predicted against FE mass, and FE stress utilization](figures/verification.png)

*nTop checks of the 26 analyzed designs (Fig. 4): predicted against FE mass, and FE stress utilization at the highest margin level for which each
design was selected. Open symbols exceed the stress allowable.*

![Predicted mass of the search optimum relative to the case reference against requirement floor](figures/search.png)

*Predicted mass of the search optimum relative to its case reference, against requirement floor, one line per margin level (Fig. S5).*

![All seven surrogate outputs against FE on the held-out test](figures/surrogate_all_outputs.png)

*All seven outputs on the held-out test, with the coverage of each component's stress upper bound (Fig. S6).*

![Skin mesh grading study](figures/mesh_study.png)

*Skin mesh grading study (Fig. S9).*

## Provenance

The final run is `runs/20261118T130511Z_everything` of the inverse design project. `sizing_all.csv` and `calibration_report.json` are outputs of
`library_search_sizing.py` and `calibrate_shape.py` in that run. The other files were written by the paper's scripts from that run and from the nTop
results: `test_predictions.csv` (the final model's predictions on its held-out test, no fit) and `accuracy.json` by `compute_predictions.py` and
`make_accuracy.py`, the `verification/` files by `make_validation.py`, `stress_diagnostic.json` by `stress_diagnostic.py`, and the mesh study tables
by `make_mesh_study.py`. Those scripts read the original workstation's folders and are not in this repository. `paper_tables.py` recomputes the
tables from the copies here, and `../model/check_model.py` reproduces `test_predictions.csv` from the released model.
