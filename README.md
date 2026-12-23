# BlendedNet++ Structures

An aerostructural dataset and inverse-design benchmark for blended wing body (BWB) aircraft: finite element analyses of 13,989 designs, the
method that searches them for the lightest feasible airframe, and the designs it generated, each analyzed again in FE. This repository accompanies
the paper "BlendedNet++ Structures: An Aerostructural Dataset and Inverse Design Benchmark for Blended Wing Body Aircraft" (AIAA SciTech 2027 Forum).

<p align="center">
  <img src="figures/structure.gif" width="78%" alt="Turntable of one dataset design: the skin fades to show the spars and wingbox, the wing ribs and the center-body frames">
</p>

*One dataset design (run 208046). The skin fades to show the internal structure: spars and wingbox in red, wing ribs in blue, center-body frames
in gold.*

| Folder | Contents |
|---|---|
| [`dataset/`](dataset/) | The dataset: 13,989 analyzed designs on 1,369 planforms, the runs analyzed afterwards to check the search optima, the failed runs with their causes, and a data dictionary. |
| [`optimization/`](optimization/) | The inverse-design method: surrogate ensemble, calibrated stress bounds, planform-library search with five independently sized structural dimensions, and the five benchmark cases. |
| [`model/`](model/) | The trained surrogate of the paper: two files of about 315 MB attached to the release [`model-20261118`](https://github.com/nicksungg/blendednet-pp-structures/releases/tag/model-20261118), their checksums, and a check against the paper's test predictions. |
| [`optimized_designs/`](optimized_designs/) | The generated designs: the reference designs and the optima within the stress allowable as nTop input files, a table of every optimum, and a figure per case. |
| [`results/`](results/) | The results of the paper: predictions on the held-out test, every row of the search, the FE outcome of each search setting and design, and a script that prints Tables 3 to 5. |
| [`ntop_pipeline/`](ntop_pipeline/) | What analyzes one design in nTop: the notebook, the FiLMNet load model and checkpoint, the airfoils, and the worker and label code. |

![Workflow of the benchmark: geometry and aerodynamic loads, shell FE analysis, the dataset, the surrogate and constrained search, and the FE-checked optimized designs](figures/overview.png)

*The workflow (Figure 1 of the paper): (a) planform, flight condition, layout and sizing, with surface pressure predicted by BlendedNet++;
(b) shell FE analysis; (c) the dataset; (d) the surrogate and the constrained search; (e) FE checks of the selected designs. Panel (b) is a
coarse-mesh example outside the dataset.*

## Dataset

Each design has 24 inputs: 10 planform parameters, 3 flight-condition variables (altitude, Mach number, angle of attack) and 11 structural
variables (five sizing variables and six layout variables for spars, ribs and center-body frames). The pipeline builds the outer shape, predicts
surface pressure and skin friction with the BlendedNet++ FiLMNet model, and applies them with a fixed inertial load and a 70 kg payload to a shell
model of the skin, spars, ribs and center-body structure in aluminum 7075-T6. Each run records the airframe mass, the payload and fuel volume, and
an area-averaged von Mises stress for each of four structural groups.

<p align="center">
  <img src="figures/gallery.gif" width="72%" alt="Animated gallery of dataset designs with the internal structure exposed">
</p>

*Dataset designs with the internal structure exposed (63 of the 1,369 planforms). Each design is scaled to its tile.*

<p align="center">
  <img src="figures/cp.gif" width="49%" alt="Turntable of the predicted pressure coefficient on the outer shape">
  <img src="figures/stress.gif" width="49%" alt="Turntable of the FE von Mises stress, first on the skin and then in the internal structure">
</p>

*Run 208046 at Mach 0.50, sea level and 10.1 deg angle of attack. Left: the pressure coefficient predicted by the load model (blue is suction,
scale from -4 to 1.2). Right: the FE von Mises stress, first on the skin and then in the internal structure (the color scale stops at 150 MPa;
the allowable is 335 MPa).*

The median airframe mass is 85 kg and the median stress utilization (largest group stress divided by the 335 MPa allowable) is 0.90. About a third
of the runs exceed the allowable, so the data lie on both sides of the feasibility boundary.

![Label distributions: stress utilization per component, airframe mass against stress utilization, and airframe mass against payload volume](dataset/figures/labels.png)

*Label distributions over the 13,989 runs: (a) stress utilization of each structural group and of the largest one, (b) airframe mass against the
largest utilization, (c) airframe mass against payload volume. The dashed lines mark the allowable.*

```python
import pandas as pd
d = pd.read_parquet("dataset/blendednet_structures.parquet")
train = d[d.in_training_table]                 # 13,989 runs; hold out by shape_key or use final_model_split
```

Read [`dataset/README.md`](dataset/README.md) before training on the data: the sampling is concentrated on one planform, and the stress label has
run-to-run scatter.

## Method

The inverse-design task: for a flight condition, find the planform, layout and sizing with the lowest airframe mass such that the stress of
every structural group stays within the 335 MPa allowable, and payload volume, fuel volume and lift-to-drag ratio stay above a fraction (the
requirement floor) of a reference design's.

1. **Surrogate.** An ensemble of histogram gradient boosting and extremely randomized trees predicts mass, the two volumes and the four group
   stresses. On the 2,051 held-out test runs (387 planforms), the median error is 1.2% for mass, at most 0.1% for the volumes, and 11 to 23% for
   the stresses.
2. **Stress margins.** Because a search that minimizes predicted mass favors designs whose stress is underestimated, the search limits a
   calibrated upper bound of each group stress, not the mean. A feasibility classifier and a data-support check screen candidates as well.
3. **Search.** For each case, the search enumerates a library of 152 analyzed planforms, the layouts recorded on each plus 512 sampled layouts,
   and 657 sizing points per layout in which the five sizing dimensions vary independently (about 53 million candidates per case), and refines
   the sizing of the lightest candidate that passes.
4. **FE check.** Every design the search selects is analyzed again in nTop.

![Surrogate predictions against FE on the held-out test, and coverage of the stress upper bounds](results/figures/surrogate_test.png)

*The surrogate on the held-out test (Figure 3 of the paper): predicted against FE mass and two group stresses, and the fraction of test labels
below the predicted stress upper bound at each margin level. Parity axes are logarithmic.*

<p align="center">
  <img src="figures/search.gif" width="72%" alt="Animation of the search for case 2: library planforms as dots of predicted mass against lift-to-drag ratio, with the lightest qualifying planform selected as the requirement floor rises">
</p>

*The search for case 2 at margin level 0.95. Each dot is one library planform at its lightest candidate that passes the stress screen. As the
requirement floor rises from 0.80 to 0.97, fewer planforms keep enough volume and lift-to-drag ratio. The lightest one that remains is selected
and analyzed in FE.*

```bash
pip install -r optimization/requirements.txt
cd optimization/src
python -m pytest -q ../tests
python train.py RUN/train                      # retrains the surrogate and reproduces the paper's surrogate report (about 20 s)
```

[`optimization/README.md`](optimization/README.md) has the calibration and search commands and what was reproduced.

## Generated designs

In all five benchmark cases, the search found designs that FE verifies and that are lighter than the case's reference design. With payload volume,
fuel volume and the predicted lift-to-drag ratio held to at least 90% of the reference's, the lightest verified designs are 3.5, 23.9, 12.7, 44.0
and 24.9% lighter than the references of cases 1 to 5. The references are recorded dataset designs, not optimized baselines. In cases 3 to 5 the
stress is far below the allowable, so the stress constraint does not bind there.

<p align="center">
  <img src="figures/cases.gif" width="100%" alt="For each of the five cases, the reference design fades into the lightest verified design, with FE masses and the mass change">
</p>

*Reference and lightest verified design of each case at a requirement floor of 0.90, with FE masses. Views are individually scaled.*

| Case | Mach | Altitude, km | Angle of attack, deg | Reference mass, kg | Optimized mass, kg | Change | Stress utilization | nTop input |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 0.50 | 0.00 | 3.0 | 54.8 | 52.8 | -3.5% | 0.45 | [`case1_run216027_52.8kg.json`](optimized_designs/ntop_inputs/case1_run216027_52.8kg.json) |
| 2 | 0.41 | 2.44 | 8.8 | 100.2 | 76.3 | -23.9% | 0.39 | [`case2_run216047_76.3kg.json`](optimized_designs/ntop_inputs/case2_run216047_76.3kg.json) |
| 3 | 0.33 | 7.39 | 4.7 | 68.3 | 59.6 | -12.7% | 0.16 | [`case3_run216038_59.6kg.json`](optimized_designs/ntop_inputs/case3_run216038_59.6kg.json) |
| 4 | 0.25 | 6.16 | 7.6 | 62.5 | 35.0 | -44.0% | 0.04 | [`case4_run216056_35.0kg.json`](optimized_designs/ntop_inputs/case4_run216056_35.0kg.json) |
| 5 | 0.16 | 10.55 | 5.5 | 110.2 | 82.8 | -24.9% | 0.01 | [`case5_run216041_82.8kg.json`](optimized_designs/ntop_inputs/case5_run216041_82.8kg.json) |

![Mass of the lightest verified design relative to its case reference at each requirement floor](results/figures/lightest_verified.png)

*Mass of the lightest verified design relative to its case reference at each requirement floor (Figure 5 of the paper). FE stress and volumes are
checked. The lift-to-drag requirement uses the surrogate's prediction.*

For each case below, the reference is on the left and the lightest verified design on the right. Top: outer shape with internal structure. Bottom:
top view of the spars, ribs and center-body frames, colored by FE von Mises stress.

**Case 1** (Mach 0.50, sea level): 54.8 kg to 52.8 kg (-3.5%).

![Case 1: the reference and the lightest verified design](optimized_designs/figures/case1_reference_vs_optimized.png)

**Case 2** (Mach 0.41, 2.44 km): 100.2 kg to 76.3 kg (-23.9%).

![Case 2: the reference and the lightest verified design](optimized_designs/figures/case2_reference_vs_optimized.png)

**Case 3** (Mach 0.33, 7.39 km): 68.3 kg to 59.6 kg (-12.7%).

![Case 3: the reference and the lightest verified design](optimized_designs/figures/case3_reference_vs_optimized.png)

**Case 4** (Mach 0.25, 6.16 km): 62.5 kg to 35.0 kg (-44.0%).

![Case 4: the reference and the lightest verified design](optimized_designs/figures/case4_reference_vs_optimized.png)

**Case 5** (Mach 0.16, 10.55 km): 110.2 kg to 82.8 kg (-24.9%).

![Case 5: the reference and the lightest verified design](optimized_designs/figures/case5_reference_vs_optimized.png)

The search covered 125 settings (5 cases x 5 requirement floors x 5 margin levels), which select 31 distinct designs. In FE, 107 settings are
verified, 3 exceed the stress allowable (all three select the same design), 6 miss a volume floor and 9 fail in the analysis.
[`optimized_designs/`](optimized_designs/) has an nTop input file for each reference design and for the 25 optima that stayed within the stress
allowable, of which 24 are verified at one or more floors. [`results/`](results/) has the outcome of every setting.

## Trained surrogate and paper tables

```bash
for f in bundle.joblib bundle_shapecal.joblib; do
  curl -L -o model/$f https://github.com/nicksungg/blendednet-pp-structures/releases/download/model-20261118/$f
done
(cd model && sha256sum -c SHA256SUMS)
python model/check_model.py                    # reproduces the paper's predictions on the held-out test
python results/paper_tables.py                 # prints Tables 3, 4 and 5 of the paper from results/
```

## Analyzing a design in nTop

```bash
cd ntop_pipeline                               # needs nTop 6.2.2, a license, and the worker's Python environment
python run_design.py solve ../optimized_designs/ntop_inputs/case2_run216047_76.3kg.json RUNS/216047 \
    --ntop-root /path/to/nTop-6.2.2 --license /path/to/license.lic --venv /path/to/venv
```

## Not included

- nTop and its license.
- The raw FE fields of the runs (stress and displacement maps and shell meshes, about 0.5 GB per run).
- The campaign controller that scheduled the runs on the cluster.

## Status

- The tests, the surrogate training, the planform-aware calibration and the first 20 tasks of the search were run from a clean clone of this
  repository, in a new environment installed from `optimization/requirements.txt`, and compared with the paper's run (see
  `optimization/README.md`). The full search was not rerun from the clone.
- The two model files match `model/SHA256SUMS`, reproduce the paper's held-out test predictions and stress margins (`model/check_model.py`), and
  the search model returns the paper's rows for the first 20 search tasks. `results/paper_tables.py` prints Tables 3, 4 and 5 as they appear in
  the paper.
- `ntop_pipeline/run_design.py` was checked for its inputs and its label computation against campaign runs. Its nTop launch has not been run yet.

## Citation

```bibtex
@inproceedings{sung2027blendednetpp_structures,
  title     = {BlendedNet++ Structures: An Aerostructural Dataset and Inverse Design Benchmark for Blended Wing Body Aircraft},
  author    = {Sung, Nicholas and Mueller, Matthew and Spreizer, Steven and Wei, Zhen and Jones, Matthew C. and Ahmed, Faez},
  booktitle = {AIAA SciTech 2027 Forum},
  year      = {2027},
  note      = {Nicholas Sung and Matthew Mueller contributed equally}
}
```
