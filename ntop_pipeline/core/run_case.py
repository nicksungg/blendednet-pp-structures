#!/usr/bin/env python3
"""Run ONE nTop 6.2.2 case (Filmnet or LBM notebook) in a self-contained dir.

  run_case.py --notebook filmnet --out-dir RUNS/filmnet/tol0.0010_rel0.0050 \
              --set "Mesh Tolerance=0.001" --set "Remesh Edge Length=0.005"

Steps: build input.json from the notebook's template + overrides, stage the
`Folder Path` dependencies (airfoil CSVs; for filmnet also .venv + point_maps),
run ntopcl with the local license, write status.json and results.json.
Only stdlib is used so any python >= 3.8 works.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

NOTEBOOKS = {
    "filmnetv12_analysis": ("analysis.ntop", "input_template.json", False),
    "filmnetv11_analysis": ("analysis.ntop", "input_template.json", False),
}

VERDICT_OK = "nTop successfully built."
VERDICT_ERR = "nTop exited with errors."
AIRFOIL_TABLES = ("NACA25118.csv", "sc20412.csv")


def env(name: str, default: str | None = None) -> str:
    v = os.environ.get(name, default)
    if v is None:
        raise SystemExit(f"env var {name} not set (source env.sh)")
    return v


def stage_symlink(link: Path, target: Path) -> None:
    if link.is_symlink():
        try:
            if link.resolve() == target.resolve():
                return
        except OSError:
            pass
        link.unlink()
    elif link.exists():
        return
    link.symlink_to(target)


def parse_override(s: str) -> tuple[str, str]:
    if "=" not in s:
        raise SystemExit(f"--set expects NAME=VALUE, got {s!r}")
    k, v = s.split("=", 1)
    return k.strip(), v.strip()


def build_inputs(template: dict, folder: Path, overrides: dict[str, str]) -> dict:
    items = []
    seen = set()
    for it in template["inputs"]:
        it = dict(it)
        it.pop("description", None)
        name = it["name"]
        if name == "Folder Path":
            it["value"] = str(folder) + os.sep
        elif name in overrides:
            raw = overrides[name]
            if it["type"] == "integer":
                it["value"] = int(float(raw))
            elif it["type"] == "vector":
                it["value"] = [float(x) for x in raw.strip("[]").split(",")]
            elif it["type"] in ("real",):
                it["value"] = float(raw)
            else:
                it["value"] = raw
            seen.add(name)
        items.append(it)
    missing = set(overrides) - seen
    if missing:
        raise SystemExit(f"overrides not in template: {sorted(missing)}")
    return {"inputs": items}


def tail_text(path: Path, nbytes: int = 8192) -> str:
    try:
        with open(path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - nbytes))
            return fh.read().decode(errors="replace")
    except OSError:
        return ""


def run_ntopcl(cmd, cwd, environ, log_path, grace_s):
    """Run ntopcl; if it prints its verdict but then hangs in the license
    logout handshake (seen with 5.x), kill it after grace_s and synthesize rc."""
    proc = subprocess.Popen(cmd, cwd=str(cwd), env=environ)
    verdict_rc = None
    deadline = None
    while True:
        try:
            return proc.wait(timeout=5.0), False
        except subprocess.TimeoutExpired:
            pass
        if deadline is None:
            tail = tail_text(log_path)
            if VERDICT_ERR in tail:
                verdict_rc, deadline = 72, time.time() + grace_s
            elif VERDICT_OK in tail:
                verdict_rc, deadline = 0, time.time() + grace_s
        elif time.time() >= deadline:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            return verdict_rc, True


def harvest_results(out_dir: Path) -> dict:
    """Collect the small summary CSV(s) the notebook exports into out_dir plus
    the output.json values. Large exports (STL, point maps) are only listed."""
    res: dict = {"summary_csv": {}, "outputs": {}, "files": {}}
    for p in sorted(out_dir.iterdir()):
        if p.is_symlink() or p.is_dir():
            continue
        if p.suffix == ".csv" and p.stat().st_size < 20_000:
            with open(p, newline="") as fh:
                rows = list(csv.reader(fh))
            if len(rows) >= 2:
                res["summary_csv"][p.name] = dict(zip(rows[0], rows[1]))
        if p.suffix in (".csv", ".stl", ".vtk", ".json", ".txt"):
            res["files"][p.name] = p.stat().st_size
    outj = out_dir / "output.json"
    if outj.exists():
        try:
            for o in json.loads(outj.read_text()):
                val = o.get("value", {})
                res["outputs"][o["name"]] = val.get("val", val)
        except (json.JSONDecodeError, KeyError, TypeError):
            pass
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--notebook", choices=NOTEBOOKS, required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--set", action="append", default=[], help="NAME=VALUE input override")
    ap.add_argument("--maxthreads", type=int, default=0)
    ap.add_argument("--logout-grace", type=float, default=180.0)
    args = ap.parse_args()

    v4_root = Path(env("V4_ROOT"))
    ntop_file, tpl_name, needs_gpu = NOTEBOOKS[args.notebook]
    ntop_path = v4_root / ntop_file
    template = json.loads((v4_root / tpl_name).read_text())
    overrides = dict(parse_override(s) for s in args.set)

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    assets = Path(env("NTOP_ASSETS_DIR"))
    for name in AIRFOIL_TABLES:
        stage_symlink(out_dir / name, (assets / name).resolve())
    if args.notebook.startswith("filmnet"):
        venv = Path(env("NTOP_VENV_SOURCE"))
        stage_symlink(out_dir / ".venv", venv)
        # filmnet_direct_stl.py writes its point-map CSVs next to its RESOLVED
        # __file__ (Path(__file__).resolve().parent / "outputs"), so a symlinked
        # script would make every run write into the shared source dir and
        # concurrent sweep jobs with the same geometry tag would clobber each
        # other. COPY the small scripts/json so outputs stay inside this run
        # dir; only the 3 MB checkpoint dir is symlinked (read-only).
        pm_src = Path(env("NTOP_POINT_MAPS_SOURCE"))
        pm_dst = out_dir / "point_maps"
        pm_dst.mkdir(exist_ok=True)
        for child in pm_src.iterdir():
            if child.name in ("outputs", "__pycache__"):
                continue
            if child.is_dir():
                stage_symlink(pm_dst / child.name, child.resolve())
            else:
                dst = pm_dst / child.name
                if dst.is_symlink():
                    dst.unlink()
                shutil.copy2(child, dst)
        (pm_dst / "outputs").mkdir(exist_ok=True)

    inputs = build_inputs(template, out_dir, overrides)
    in_path = out_dir / "input.json"
    out_path = out_dir / "output.json"
    log_path = out_dir / "ntopcl.log"
    in_path.write_text(json.dumps(inputs, indent=2))
    log_path.write_text("")
    for stale in ("status.json", "results.json"):
        (out_dir / stale).unlink(missing_ok=True)

    ntopcl = env("NTOPCL")
    cmd = [ntopcl, "--trustnotebook", "-v2", f"--logfile={log_path}",
           "-j", str(in_path), "-o", str(out_path)]
    if args.maxthreads:
        cmd += ["--maxthreads", str(args.maxthreads)]
    lic = os.environ.get("NTOP_LICENSE")
    if lic:
        cmd += ["--license", lic]
    else:
        cmd += ["--username", env("NTOP_USERNAME"), "--password", env("NTOP_PASSWORD")]
    cmd.append(str(ntop_path))

    ntop_root = str(Path(ntopcl).parent)
    environ = {**os.environ,
               "LD_LIBRARY_PATH": ":".join(x for x in (
                   ntop_root, env("NTOP_LBM_LIB_PATH", ""),
                   os.environ.get("LD_LIBRARY_PATH", "")) if x),
               # nTop Fluids needs this to find its bundled python/CUDA runtime
               "NTOP_LBM_PATH": os.environ.get("NTOP_LBM_PATH") or str(Path(ntop_root) / "lbm" / "ntoplbm.bin")}
    meta = {"notebook": args.notebook, "overrides": overrides,
            "host": os.uname().nodename, "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"), "executable": ntopcl,
            "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[run_case] {args.notebook} -> {out_dir}\n[run_case] overrides={overrides}", flush=True)

    t0 = time.time()
    rc, killed = run_ntopcl(cmd, out_dir, environ, log_path, args.logout_grace)
    elapsed = time.time() - t0
    tail = tail_text(log_path, 4000)
    verdict = "ok" if VERDICT_OK in tail else ("error" if VERDICT_ERR in tail else "unknown")
    errors = [ln for ln in log_path.read_text(errors="replace").splitlines() if "[E]" in ln]
    status = {"returncode": rc, "elapsed_s": round(elapsed, 1), "verdict": verdict,
              "killed_after_verdict": killed, "n_error_lines": len(errors),
              "first_errors": errors[:8], "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    if rc < 0:
        # signal death (OOM/preempt): leave no status.json so a re-sweep retries
        print(f"[run_case] signal death rc={rc} after {elapsed:.0f}s", file=sys.stderr)
        (out_dir / "status.partial.json").write_text(json.dumps(status, indent=2))
        return 70
    results = harvest_results(out_dir)
    results.update({"notebook": args.notebook, "overrides": overrides,
                    "elapsed_s": round(elapsed, 1), "returncode": rc, "verdict": verdict})
    (out_dir / "results.json").write_text(json.dumps(results, indent=2))
    (out_dir / "status.json").write_text(json.dumps(status, indent=2))
    print(f"[run_case] rc={rc} verdict={verdict} elapsed={elapsed:.0f}s "
          f"summary={list(results['summary_csv'])} outputs={results['outputs']}", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
