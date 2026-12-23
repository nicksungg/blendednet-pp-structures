# nTop analysis pipeline

What analyzes one design: the nTop notebook, the FiLMNet load model with its checkpoint, the airfoil files, and the worker and label code of the
dataset's runs. `run_design.py` runs them for a single design. It needs nTop 6.2.2 with a license and a Python environment.

| Path | What it is |
|---|---|
| `run_design.py` | Analyzes one design (`solve`) or recomputes the labels from existing exports (`labels`). |
| `core/models/_shared_v12/analysis.ntop` | The nTop notebook of every dataset run (sha256 `43ca9936…e17e`), with its `input_template.json`. |
| `core/point_maps_v19/` | The FiLMNet aerodynamic load model the notebook calls: model definition, checkpoint, normalization, and the script that evaluates pressure and skin friction on the outer shape. |
| `core/assets/` | The airfoil coordinate files the notebook reads (`NACA25118.csv`, `sc20412.csv`). |
| `core/run_case.py` | Stages a run folder and launches `ntopcl`, as the campaign worker did. |
| `core/area_analysis.py`, `core/worker.py`, `core/common.py` | The label code: peak search, area-mean von Mises stress per component at 5, 10 and 20 mm, displacements. `worker.py` and `common.py` are the campaign's files, unchanged, so they still carry the paths of the workstation they ran on; `run_design.py` reads only their label functions. |
| `requirements-worker.txt` | The Python 3.13 environment of the worker (PyTorch, pyvista, flightcondition, SciPy, pandas). |
| `examples/run208046.json` | The nTop input file of one dataset run. |

Fixed for every run: aluminum 7075-T6, a 70 kg payload, accelerations of +3 g, -2.5 g and -5 g, mesh tolerance 0.0005 with growth 1.1, and an
allowable of 335 MPa (503 MPa yield / 1.5).

## Analyze one design

Requirements:
- nTop 6.2.2 (`ntopcl`) and a license file. Neither is in this repository.
- A Python 3.13 environment with `requirements-worker.txt`. The notebook runs the load model with the interpreter at `<run folder>/.venv`; on
  Linux it also expects `.venv/Scripts/python.exe`, so add that path as a link to `bin/python`.
- About 100 GiB of memory (median peak 97 GiB, largest 233 GiB) and about one hour on 8 cores per design.

```bash
python run_design.py solve ../optimized_designs/ntop_inputs/case2_run216047_76.3kg.json RUNS/216047 \
    --ntop-root /path/to/nTop-6.2.2 --license /path/to/license.lic --venv /path/to/venv
python run_design.py labels RUNS/216047        # recompute the labels from existing exports
```

`solve` calls `core/run_case.py`, the script the campaign worker called, with the same notebook and inputs, and then computes the labels with the
worker's own peak search and area integration. It writes `labels.json` (mass, volumes, component stresses, utilization, displacements) next to
nTop's exports.

What has been checked: for dataset run 208046 (`examples/run208046.json`), `solve --dry-run` writes the same `input.json` that the campaign passed
to nTop, and `labels` reproduces the campaign's twelve area-mean stresses, root-to-tip displacements and raw peaks to the last digit. For run 216047,
the lightest verified design of case 2, `solve --dry-run` likewise writes the `input.json` that the campaign passed to nTop. The `ntopcl` launch from
`run_design.py` itself has not been exercised yet; the campaign launched the same `run_case.py` through its own job runner.

## Caveats

- The stress labels have no per-run mesh-convergence check. Under remeshing, the 20 mm label scatters by about 20 to 25%.
- The geometry fails reliably on some center-body layouts: the block `Profile_37` at 10 or 12 center-body spars, and `Mesh_59` at 5 spars with 9 ribs,
  11 with 9, and 8 with 11. The layout with 10 spars and 11 ribs also crashes more often and runs about twice as long. `../dataset/failed_runs.csv`
  lists every failed run with its cause.
- Native geometry and mesh failures were recorded as they are. Inputs, geometry, loads and labels were never changed to make a run pass.
