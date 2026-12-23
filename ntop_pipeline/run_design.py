#!/usr/bin/env python3
"""Analyze ONE design with the pipeline's own code, without the campaign controller.

    run_design.py solve  INPUT_JSON OUT_DIR --ntop-root DIR --license FILE --venv DIR [--maxthreads 8] [--dry-run]
    run_design.py labels OUT_DIR

solve   builds OUT_DIR/input.json from the notebook's template and the values in INPUT_JSON, stages the notebook's dependencies and runs ntopcl,
        by calling core/run_case.py exactly as the campaign worker does (same notebook, same overrides, same environment variables),
        then computes the labels. --dry-run stops before ntopcl: it writes input.json and prints the command.
labels  computes the dataset's labels from the exports in OUT_DIR and writes OUT_DIR/labels.json: airframe mass, payload and fuel volume, the
        area-mean von Mises stress of each component at 5, 10 and 20 mm, the stress utilization and controlling component, and the root-to-tip
        displacements. The peak search, the area integration and the metric selection are the worker's own functions (hotspots and metrics are
        read from core/worker.py and common.py; analyze_case is imported from area_analysis.py).

INPUT_JSON is an nTop input file as in optimized_designs/ntop_inputs/ ({"inputs": [{"name": ..., "type": ..., "value": ...}, ...]}); its
"Folder Path" entry is ignored (the run folder is used). --venv is a Python environment with the packages of
requirements-worker.txt; the notebook calls <Folder Path>/.venv to run the load model, and on Linux it expects the interpreter
at .venv/Scripts/python.exe as well, so create that path as a link to bin/python. --ntop-root is the nTop 6.2.2 installation that holds ntopcl.

Status: the labels step reproduces the campaign's analysis of run 208046 to the last digit, and the generated input.json equals the one that run
received. The ntopcl launch from this script has not been exercised yet; the campaign ran the same run_case.py through its own job runner."""
import argparse, ast, gc, json, math, os, subprocess, sys, tempfile  # noqa: F401  (gc and math are used by the extracted worker functions)
from pathlib import Path

HERE = Path(__file__).resolve().parent; CORE = HERE / "core"; MODEL = CORE / "models" / "_shared_v12"
ALLOWABLE_MPA = 503.0 / 1.5
MESH_KEYS = ("Remesh Edge Length", "Mesh Tolerance", "Skin Edge Length Factor")


def worker_function(module, name):
    """A function of the campaign worker, compiled from its source unchanged. The modules themselves cannot be imported outside a campaign job
    folder (they read campaign.json at import)."""
    tree = ast.parse((CORE / module).read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    ns = {"gc": gc, "math": math, "json": json}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(CORE / module), "exec"), ns)
    return ns[name]


def fmt_override(name, value):
    """NAME=VALUE as run_case.py parses it (same serialization as worker.fmt_override)."""
    raw = ",".join(repr(float(x)) for x in value) if isinstance(value, (list, tuple)) else repr(value) if isinstance(value, float) else str(value)
    return f"{name}={raw}"


def read_inputs(path):
    return {i["name"]: i["value"] for i in json.loads(Path(path).read_text())["inputs"] if i["name"] != "Folder Path"}


def solve(args):
    values = read_inputs(args.input_json); out = Path(args.out_dir).resolve(); out.mkdir(parents=True, exist_ok=True)
    template = {i["name"] for i in json.loads((MODEL / "input_template.json").read_text())["inputs"]}
    assert set(values) <= template, f"inputs not in the notebook template: {sorted(set(values) - template)}"
    sets = [fmt_override(k, v) for k, v in values.items()]
    if args.dry_run:
        sys.path.insert(0, str(CORE)); import run_case
        inputs = run_case.build_inputs(json.loads((MODEL / "input_template.json").read_text()), out, dict(run_case.parse_override(s) for s in sets))
        (out / "input.json").write_text(json.dumps(inputs, indent=2) + "\n")
        print(f"wrote {out / 'input.json'}; ntopcl was not started (--dry-run)"); return 0
    root = Path(args.ntop_root).resolve(); venv = Path(args.venv).resolve()
    # nTop's temporary files go to node-local storage, as in the campaign ($SLURM_TMPDIR under Slurm, else the system temporary folder).
    tmp = Path(os.environ.get("SLURM_TMPDIR") or tempfile.gettempdir()) / f"ntop_run_design_{os.getuid()}_{os.getpid()}"; tmp.mkdir(mode=0o700, parents=True, exist_ok=True)
    for p, what in ((root / "ntopcl", "ntopcl"), (Path(args.license), "license file"), (venv / "bin" / "python", "environment interpreter"),
                    (venv / "Scripts" / "python.exe", "interpreter path the notebook calls (link it to bin/python)")):
        assert Path(p).exists(), f"{what} not found: {p}"
    env = dict(os.environ, V4_ROOT=str(MODEL), NTOP_ROOT=str(root), NTOPCL=str(root / "ntopcl"), NTOP_LICENSE=str(Path(args.license).resolve()),
               NTOP_LBM_LIB_PATH=str(root / "lbm"), NTOP_LBM_PATH=str(root / "lbm" / "ntoplbm.bin"),
               LD_LIBRARY_PATH=f"{root}:{root / 'lbm'}" + (":" + os.environ["LD_LIBRARY_PATH"] if os.environ.get("LD_LIBRARY_PATH") else ""),
               NTOP_ASSETS_DIR=str(CORE / "assets"), NTOP_VENV_SOURCE=str(venv), NTOP_POINT_MAPS_SOURCE=str(CORE / "point_maps_v19"), NTOP_PY=str(venv / "bin" / "python"),
               CUDA_VISIBLE_DEVICES="", PYTHONUNBUFFERED="1", PYTHONNOUSERSITE="True", MPLBACKEND="Agg", TMPDIR=str(tmp), TMP=str(tmp), MPLCONFIGDIR=str(tmp / "mplconfig"),
               XDG_CACHE_HOME=str(tmp / "cache"), XDG_DATA_HOME=str(tmp / "data"),
               OMP_NUM_THREADS=str(args.maxthreads), MKL_NUM_THREADS=str(args.maxthreads), OPENBLAS_NUM_THREADS=str(args.maxthreads))
    cmd = [str(venv / "bin" / "python"), str(CORE / "run_case.py"), "--notebook", "filmnetv12_analysis", "--out-dir", str(out), "--maxthreads", str(args.maxthreads)]
    for s in sets:
        cmd += ["--set", s]
    print("running:", " ".join(cmd[:8]), f"... ({len(sets)} inputs)", flush=True)
    rc = subprocess.call(cmd, cwd=MODEL, env=env)
    status = json.loads((out / "status.json").read_text()) if (out / "status.json").exists() else {}
    if rc != 0 or status.get("verdict") != "ok" or status.get("n_error_lines"):
        print(f"nTop did not finish cleanly (return code {rc}, verdict {status.get('verdict')}); see {out / 'ntopcl.log'}. Labels were not computed."); return 1
    return labels(args)


def labels(args):
    sys.path.insert(0, str(CORE)); import area_analysis as area
    out = Path(args.out_dir).resolve()
    sys.modules.setdefault("area_analysis", area)
    hotspots, metrics = worker_function("worker.py", "hotspots"), worker_function("common.py", "metrics")
    v = read_inputs(out / "input.json"); C1 = float(v["C1"]); summary = {}
    for r in json.loads((out / "results.json").read_text()).get("summary_csv", {}).values():
        summary.update(r)
    peaks = hotspots(out)
    band = max(5.0, 0.005 * C1)  # as in the campaign's area analysis settings
    config = dict(radii_mm=[5.0, 10.0, 20.0], root_span_mm=C1 * (v["B1/C1"] + v["B2/C1"]), root_band_halfwidth_mm=band,
                  tip_span_mm=C1 * (v["B1/C1"] + v["B2/C1"] + v["B3/C1"]), tip_band_width_mm=band, summary_displacement_units="mm")
    case = dict(tag="run", skin_factor=v["Skin Edge Length Factor"], edge_mm=v["Remesh Edge Length"] * C1, tolerance_mm=v["Mesh Tolerance"] * C1, **summary)
    with tempfile.TemporaryDirectory() as t:  # analyze_case reads <ROOT>/runs/filmnetv7/<tag>
        (Path(t) / "runs" / "filmnetv7").mkdir(parents=True); (Path(t) / "runs" / "filmnetv7" / "run").symlink_to(out, target_is_directory=True)
        area.ROOT = Path(t); result = area.analyze_case(case, config, {r["component"]: r["location_mm"] for r in peaks["components"]})
    m = metrics(result)
    lab = dict(mass_kg=float(summary["Aircraft Empty Weight"]), payload_volume_m3=float(summary["Payload Volume"]) / 1e9, fuel_volume_m3=float(summary["Fuel Volume"]) / 1e9,
               stress_area20_max_mpa=m["max_component_area_mean_mpa"], controlling_component=m["controlling_component"], u_area20=m["max_component_area_mean_mpa"] / ALLOWABLE_MPA,
               **{f"stress_{a['component']}_r{int(a['radius_mm'])}_mpa": a["area_mean_stress_mpa"] for a in result["area_stresses"]},
               left_root_to_tip_mm=m["left_root_to_tip_mm"], right_root_to_tip_mm=m["right_root_to_tip_mm"], max_displacement_mm=float(summary["Max Displacement"]),
               raw_peak_mpa=peaks["raw_export_global_peak_mpa"], **{f"raw_peak_{r['component']}_mpa": r["peak_stress_mpa"] for r in peaks["components"]},
               fe_model_dof=float(summary["FE Model DOF"]))
    (out / "labels.json").write_text(json.dumps(lab, indent=2) + "\n"); (out / "analysis.json").write_text(json.dumps(result, indent=2) + "\n") if not (out / "analysis.json").exists() else None
    print(json.dumps({k: (round(x, 4) if isinstance(x, float) else x) for k, x in lab.items() if not k.startswith(("raw_", "stress_")) or k.endswith("_r20_mpa") or k == "stress_area20_max_mpa"}, indent=1))
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0]); sub = ap.add_subparsers(dest="step", required=True)
    s = sub.add_parser("solve"); s.add_argument("input_json"); s.add_argument("out_dir"); s.add_argument("--ntop-root"); s.add_argument("--license"); s.add_argument("--venv")
    s.add_argument("--maxthreads", type=int, default=8); s.add_argument("--dry-run", action="store_true")
    l = sub.add_parser("labels"); l.add_argument("out_dir")
    a = ap.parse_args()
    if a.step == "solve" and not a.dry_run:
        assert a.ntop_root and a.license and a.venv, "solve needs --ntop-root, --license and --venv (or --dry-run)"
    sys.exit(solve(a) if a.step == "solve" else labels(a))
