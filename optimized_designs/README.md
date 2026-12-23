# Optimized designs

Designs returned by the surrogate-based inverse-design search of the BlendedNet++ Structures paper, with the result of analyzing each one in the
nTop finite element pipeline of this repository. Every design is all aluminum 7075-T6 with a 70 kg payload and the pipeline's fixed load and mesh settings.

## Files

| File | Contents |
|---|---|
| `designs.csv` | One row per design: the five reference designs (the lightest recorded dataset design of each benchmark case at its flight condition, analyzed again) and the 31 distinct optima of the search. Columns: the nTop inputs, the surrogate's predicted mass, the FE state, mass, stress utilization and volumes, the requirement floors at which the design is verified, and the settings it was selected for. |
| `ntop_inputs/*.json` | An nTop input file for each reference design and each optimum that stayed within the stress allowable in FE (25 of 31, of which 24 are verified at one or more floors), in the format of the `input.json` that `../ntop_pipeline/core/run_case.py` passes to `ntopcl`. |
| `figures/*.png` | For each case, the reference and the lightest verified design: outer shape with internal structure, and a top view of the internal structure colored by FE von Mises stress. |

A design is *verified* at a requirement floor when its FE stress utilization (largest 20 mm area-mean von Mises stress over spars, skin, ribs and
center-body structure, divided by the 335 MPa allowable) is at most 1 and its FE payload and fuel volume, and its predicted lift-to-drag ratio, are at
least that fraction of the reference design's.

## Lightest verified design per case (requirement floor 0.90)

| Case | Mach | Altitude, km | Angle of attack, deg | Reference mass, kg | Optimized run | Mass, kg | Change | Utilization | Centerline chord, m | Span, m | Wing ribs / center-body spars / center-body ribs | nTop input |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|---|
| 1 | 0.50 | 0.00 | 3.0 | 54.8 | 216027 | 52.8 | -3.5% | 0.45 | 3.21 | 5.10 | 3 / 4 / 5 | `case1_run216027_52.8kg.json` |
| 2 | 0.41 | 2.44 | 8.8 | 100.2 | 216047 | 76.3 | -23.9% | 0.39 | 3.48 | 6.75 | 3 / 11 / 5 | `case2_run216047_76.3kg.json` |
| 3 | 0.33 | 7.39 | 4.7 | 68.3 | 216038 | 59.6 | -12.7% | 0.16 | 3.31 | 5.69 | 3 / 4 / 5 | `case3_run216038_59.6kg.json` |
| 4 | 0.25 | 6.16 | 7.6 | 62.5 | 216056 | 35.0 | -44.0% | 0.04 | 2.93 | 4.18 | 4 / 5 / 5 | `case4_run216056_35.0kg.json` |
| 5 | 0.16 | 10.55 | 5.5 | 110.2 | 216041 | 82.8 | -24.9% | 0.01 | 3.56 | 7.06 | 7 / 7 / 5 | `case5_run216041_82.8kg.json` |

The reference mass is the value recorded in the dataset. Each reference is a recorded dataset design with a sampled layout, not an optimized baseline.
All five reference designs stayed within the allowable when they were analyzed again (`fe_utilization` of the `reference` rows in `designs.csv`).
In cases 3 to 5 the stress is far below the allowable (reference utilization 0.13, 0.02, 0.01), so the stress constraint does not bind there.

## Reference and lightest verified design of each case

Top: outer shape with internal structure. Bottom: top view of the spars, ribs and center-body frames, colored by FE von Mises stress.

**Case 1.** The reference (left), 54.8 kg, and the lightest verified design at floor 0.90 (right), run 216027, 52.8 kg (-3.5%).

![Case 1: the reference and the lightest verified design](figures/case1_reference_vs_optimized.png)

**Case 2.** The reference (left), 100.2 kg, and the lightest verified design at floor 0.90 (right), run 216047, 76.3 kg (-23.9%).

![Case 2: the reference and the lightest verified design](figures/case2_reference_vs_optimized.png)

**Case 3.** The reference (left), 68.3 kg, and the lightest verified design at floor 0.90 (right), run 216038, 59.6 kg (-12.7%).

![Case 3: the reference and the lightest verified design](figures/case3_reference_vs_optimized.png)

**Case 4.** The reference (left), 62.5 kg, and the lightest verified design at floor 0.90 (right), run 216056, 35.0 kg (-44.0%).

![Case 4: the reference and the lightest verified design](figures/case4_reference_vs_optimized.png)

**Case 5.** The reference (left), 110.2 kg, and the lightest verified design at floor 0.90 (right), run 216041, 82.8 kg (-24.9%).

![Case 5: the reference and the lightest verified design](figures/case5_reference_vs_optimized.png)

## Viewing a design in nTop

1. Open `../ntop_pipeline/core/models/_shared_v12/analysis.ntop` (nTop 6.2.2).
2. Load the values of one `ntop_inputs/*.json` file into the notebook's inputs, or pass the file to `ntopcl` with `-j`, as `../ntop_pipeline/core/run_case.py` does:
   `ntopcl --trustnotebook -j <file>.json -o output.json analysis.ntop`.
3. Set `Folder Path` (the first input, a placeholder in these files) to a folder that holds the airfoil files `NACA25118.csv` and `sc20412.csv`
   from `../ntop_pipeline/core/assets/` and the load-model scripts in `point_maps/`, with the Python environment the notebook calls; `run_case.py` prepares
   such a folder for each run.

The other inputs are the design itself: `C1` and the nine planform ratios and sweeps, the flight condition (`KCAS`, `Altitude` in kft, `AOA`), the five
sizing inputs as fractions of `C1`, the six layout inputs, and the fixed payload mass, acceleration vector and mesh settings.
