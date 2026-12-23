# BlendedNet++ Structures dataset

Finite element results for blended wing body (BWB) aircraft: each row is one design, solved once in an nTop shell model under an aerodynamic load from
the BlendedNet++ FiLMNet surrogate plus a fixed inertial load. Every design is all aluminum 7075-T6 with a 70 kg payload.

![Eight dataset geometries with their internal structure exposed](figures/gallery.png)

*Eight dataset geometries with internal structure exposed (Figure 2 of the paper). Each design is scaled to its tile.*

| File | Contents |
|---|---|
| `blendednet_structures.csv`, `.parquet` | One row per analyzed run: 24 inputs, labels, sampling provenance, cost and caveat flags. |
| `failed_runs.csv` | One row per finished run that was not analyzed, with its inputs and the cause. |
| `data_dictionary.csv` | Group, unit and description of every column of both tables. |
| `summary.json` | Row counts by sampling stream and by failure cause. |
| `figures/` | The pictures in this README, from the paper. |

## What a row contains

**Inputs (24).**
- Planform (10): `C1_mm` (centerline chord, 2,500 to 4,000 mm), the chord ratios `c2_over_c1`, `c3_over_c1`, `c4_over_c1`, the span ratios
  `b1_over_c1`, `b2_over_c1`, `b3_over_c1`, the midchord position `x3_over_c1`, and the leading-edge sweeps `s1` and `s3` (deg).
- Flight (3): `altitude_kft` (0 to 40), `mach` (0.05 to 0.5), `aoa_deg` (-8 to 16). `kcas_kt` and `reynolds` are derived.
- Sizing (5), as fractions of `C1`: `skin_thickness`, `spar_thickness`, `rib_thickness`, `fuselage_struct_thickness` (the **depth** of the
  center-body frames) and `fuselage_struct_width` (their **shell thickness**).
- Layout (6): `n_of_ribs` (wing ribs per side, 3 to 14), `front_spar_chord_frac` (0.25 to 0.35), `rear_spar_chord_frac` (0.55 to 0.75),
  `wingbox_cutout` (0.01 to 0.05 of `C1`), `n_of_fuselage_spars` (3 to 12), `n_of_fuselage_ribs` (3, 5, 7, 9 or 11).

**Labels.**
- `mass_kg`: mass of skin, spars, ribs and frames (no payload, fuel or systems).
- `payload_volume_m3`, `fuel_volume_m3`.
- `stress_<component>_r20_mpa` for `spar`, `skin`, `ribs`, `fuselage`: von Mises stress averaged over the part of that component's surface within
  20 mm of its highest-stress node. The 5 and 10 mm averages and the raw pointwise peaks are diagnostics; the raw peaks sit on joint singularities.
- `stress_area20_max_mpa` is the largest of the four, `controlling_component` names it, and `u_area20` divides it by the 335.33 MPa allowable
  (503 MPa yield / 1.5). Runs above the allowable are kept.
- `max_displacement_mm`, `left_root_to_tip_mm`, `right_root_to_tip_mm`, `fe_model_dof`.

![Label distributions: stress utilization per component, airframe mass against stress utilization, and airframe mass against payload volume](figures/labels.png)

*Label distributions over the 13,989 runs (Fig. S4 of the paper's supplement): (a) stress utilization of each component and of the largest one,
(b) airframe mass against the largest utilization, (c) airframe mass against payload volume. Utilizations above 2 are drawn at 2, and the dashed
lines mark the allowable.*

**Provenance and splits.**
- `stream`: how the design was proposed (exploration, planform_coverage, load_refinement, sizing_refinement, layout_variation, sizing_variation,
  search_infill, external_trial, verification). `lane`, `role`, `case`, `campaign` and `parent_id` give the detail. All streams form one dataset.
- `in_training_table`: the 13,989 runs on 1,369 planforms of the paper's dataset, on which its surrogate was trained. The other 42 rows were
  analyzed after that table was frozen: the 26 analyzed optima of the paper's search (`stream` verification) and 16 sizing variation runs that
  finished later. Do not train on them when reproducing the paper.
- `final_model_split`: the paper's design-grouped split (train / calibration / test).
- `shape_key`: one value per planform. Use it to hold out planforms.

## Read before use

![How the runs are distributed over planforms, Mach number, skin thickness and stress utilization](figures/sampling.png)

*Concentration of the dataset (Fig. S2 of the paper's supplement): runs per planform by rank, Mach number, skin thickness relative to its lower
bound, and the largest stress utilization, on logarithmic axes.*

- **Sampling is concentrated.** 8,879 of the 13,989 training rows are on one planform (`shape_key` `907dfefc2c009b49`), which was analyzed only
  at Mach 0.49 to 0.50 and one angle of attack, and 76% of all rows are at Mach 0.5.
  A random split by row puts near-duplicates on both sides. Split by structural design or by `shape_key`.
- **The stress label is not exactly repeatable.** No run has its own mesh-convergence check (`mesh_validation`). For 41 designs that were analyzed
  more than once with identical inputs, the ratio of the larger to the smaller utilization has a median of 1.11 (quartiles 1.01 and 1.21) and
  exceeds 3 for four of them; mass repeats to within 4.3%. The skin remesh is reproducible on the cluster but differs on the two workstations (`compute_host`).
- **Sizing mostly changes together.** In 75% of rows the five sizing variables are proportional to their lower bounds. The `sizing_variation`
  stream and the optima of the searches with independent sizing are the rows in which they are set separately.
- **Split spars.** `split_spar_shape_at_baseline` marks runs on planforms whose spar mesh separates into pieces at front spar chord 0.25; a high
  spar label there may sit on a detached strip. `spar_pieces_checked` is the measured piece count where the check was made.
- **Rows at low stress.** The exploration stream is mostly far below the allowable (median utilization about 0.01).
- **Failures are data.** `failed_runs.csv` lists the designs that nTop could not build, mesh or solve (`failure_block` names the notebook block),
  along with runs lost to the scheduler. Nothing was altered to make a run pass, and failed designs were not retried with changed inputs.
  In the recorded error messages, the cluster account names of two accounts are replaced by `account_b` and `account_c`.
- **Loads.** The aerodynamic load is one-way (computed on the undeformed shape). nTop computes dynamic pressure as 0.5 x 1.225 kg/m^3 x KCAS^2,
  which treats calibrated airspeed as equivalent airspeed: exact at sea level, 5% high at Mach 0.5 and 40 kft. The inertial load is one fixed
  acceleration vector (+3 g, -2.5 g, -5 g in x, y, z) with inertia relief; it is a benchmark load, not a trimmed maneuver.

The raw FE fields (stress and displacement maps, shell meshes; about 0.5 GB per run) are not in this repository.

## Loading

```python
import pandas as pd
d = pd.read_parquet("dataset/blendednet_structures.parquet")          # or read_csv(..., float_precision="round_trip")
train = d[d.in_training_table]                                         # the paper's training table
```

`optimization/src/common.py` (`load_data`) reads the CSV with exact float parsing and returns the training table in its original row order,
which reproduces the paper's splits and fits.
