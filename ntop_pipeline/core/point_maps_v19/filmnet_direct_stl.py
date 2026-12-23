#!/usr/bin/env python3
"""ISOLATED V19 campaign copy of filmnet_direct_stl.py.

Two authorized changes vs the shared source
(/home/nicholas/ntop_runs/decodeibm_v7_validation_20261014/point_maps and the ORCD
 ntop_automate_v2/point_maps copy); everything else (network weights, normalization,
normals, coefficients, dimensional physics downstream in nTop) is byte-for-byte preserved:

  (1) QUERY-COORDINATE SCALE FIX.  The FiLMNet is conditioned on a fixed 1 m-reference
      shape (geometry CLI args are ratio*1000; conditioning C1 is pinned at 1000) and its
      coord_min/max span a ~1 m reference aircraft.  The nTop model exports the OML STL in
      physical mm at the ACTUAL root chord C1, and passes --length_m = actual C1 in metres.
      The original script queried the net at pts_mm/1000 (= actual-scale metres), so for
      C1 != 1000 mm it sampled the wrong region of the reference field.  We now query the
      net at pts_mm/(1000*length_m) (= 1 m-reference scale) so homologous points on
      geometrically similar aircraft map to identical query coordinates and therefore
      identical predicted coefficients.  The EXPORTED point-map XYZ stay physical metres
      (pts_mm/1000) so nTop maps coefficients onto the true physical surface.  At
      length_m == 1.0 this is the identity, so the validated 1 m convergence baseline is
      unaffected.  (See provenance/aero_coordinate_mapping_finding.json.)

  (2) FLIGHT-ENVELOPE GUARD.  The legacy KCAS [25,250] guard rejected valid requested
      flight conditions (V19 KCAS spans ~14.26-330.74 over alt[0,40]kft x Mach[0.05,0.5]).
      It is replaced with validation of the actually requested/trained envelope: altitude,
      length, AoA and the derived Mach; the Reynolds number is recorded and FLAGGED when it
      lies far outside the training distribution, but requested flight values are NEVER
      clipped.  A per-case *_flight_provenance.json records alt/kcas/Mach/Re/length_m.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pyvista as pv
import trimesh
import torch
from flightcondition import FlightCondition, unit

from film_model_v1 import FiLMNet

# Geometry / angle / altitude / length ranges are the ORIGINAL trained ranges (unchanged).
RANGES = {
    "altitude_kft": (0.0, 40.0),
    "length_m": (0.1, 10.0),
    "alpha_deg": (-8.0, 16.0),
    "B1": (100.0, 200.0),
    "B2": (50.0, 200.0),
    "B3": (350.0, 700.0),
    "C2": (550.0, 850.0),
    "C3": (180.0, 280.0),
    "C4": (60.0, 90.0),
    "S1": (40.0, 60.0),
    "S3": (20.0, 40.0),
    "X3": (0.50, 0.65),
}

# V19 campaign flight envelope used only to VALIDATE (not clip) the derived Mach.
CAMPAIGN_MACH_RANGE = (0.05, 0.5)
MACH_VALIDATE_TOL = 5e-3          # KCAS->Mach round-trip / rounding slack
RE_FLAG_ZSCORE = 3.0             # |z| beyond this vs training flight stats -> flagged (not clipped)

C1_FIXED = 1000.0
OPENVSP_UNIT_DIVISOR = 1000.0
SCRIPT_DIR = Path(__file__).resolve().parent
CAMPAIGN_FIX_ID = "v19-querycoord-lengthm-and-flightguard"

DEFAULT_NORM = SCRIPT_DIR / "norm_stats.json"
DEFAULT_WEIGHTS = SCRIPT_DIR / "checkpoints" / "film_best.pth"


def check_range(name: str, value: float):
    lo, hi = RANGES[name]
    if value < lo or value > hi:
        raise ValueError(f"{name}={value} outside allowed range [{lo}, {hi}]")


def normalize_x3_value(x3: float) -> float:
    if x3 > 1.5:
        return x3 / C1_FIXED
    return x3


def load_norm_stats(path: Path):
    with path.open("r") as f:
        raw = json.load(f)
    return {k: np.array(v, dtype=np.float32) for k, v in raw.items()}


def infer_arch(sd: dict):
    cond_dim = int(sd["modulation_net.fc.0.weight"].shape[1])
    hidden_dim = int(sd["mlp.layers.0.weight"].shape[0])
    coord_dim = int(sd["mlp.layers.0.weight"].shape[1])
    output_dim = int(sd["mlp.output_layer.weight"].shape[0])
    layer_ids = {int(k.split(".")[2]) for k in sd if k.startswith("mlp.layers.") and k.endswith(".weight")}
    num_layers = (max(layer_ids) + 1) + 1 if layer_ids else 4
    extra_ids = {int(k.split(".")[2]) for k in sd if k.startswith("mlp.extra.") and k.endswith(".weight")}
    extra_layers = (max(extra_ids) + 1) if extra_ids else 0
    return {"cond_dim": cond_dim, "coord_dim": coord_dim, "output_dim": output_dim,
            "hidden_dim": hidden_dim, "num_layers": num_layers, "extra_layers": extra_layers}


def read_stl_robust(stl_path) -> pv.PolyData:
    """Load an STL as pyvista PolyData via trimesh (tolerates nTop's non-finite facet normals)."""
    tm = trimesh.load(str(stl_path), force="mesh", process=True)
    verts = np.asarray(tm.vertices, dtype=np.float64)
    faces = np.asarray(tm.faces, dtype=np.int64)
    pv_faces = np.hstack([np.full((len(faces), 1), 3, dtype=np.int64), faces]).ravel()
    return pv.PolyData(verts, pv_faces)


def compute_robust_normals(mesh: pv.PolyData) -> pv.PolyData:
    mesh = mesh.triangulate() if not mesh.is_all_triangles else mesh
    mesh = mesh.compute_normals(point_normals=True, auto_orient_normals=True, consistent_normals=True)
    if "Normals" in mesh.point_data:
        nrm = mesh.point_data["Normals"]
        pts = mesh.points
        if np.mean(np.sum((pts - pts.mean(0)) * nrm, axis=1)) < 0:
            mesh.point_data["Normals"] = -nrm
    return mesh


def build_cond_vector(stats: dict, re_val: float, mach: float, alpha_deg: float, geom: dict):
    flight_vals = np.array([re_val, mach, alpha_deg], dtype=np.float32)
    geom_vals = np.array([geom["B1"], geom["B2"], geom["B3"], geom["C1"], geom["C2"],
                          geom["C3"], geom["C4"], geom["S1"], geom["S3"], geom["X3"]], dtype=np.float32)
    f_mu, f_sd = stats["flight_mean"], stats["flight_std"]
    g_mu, g_sd = stats["shape_mean"], stats["shape_std"]
    f_norm = (flight_vals - f_mu) / (f_sd + 1e-12)
    g_norm = (geom_vals - g_mu) / (g_sd + 1e-12)
    return np.concatenate([f_norm, g_norm], axis=0).astype(np.float32)


def predict_coefficients(model, stats, pts_phys_m, nrm, cond_vec, device, length_m):
    """Core inference, isolated so the coordinate-scale FIX can be unit-tested directly.

    pts_phys_m : (N,3) physical surface coordinates in METRES (= STL_mm / OPENVSP_UNIT_DIVISOR).
    length_m   : actual root chord C1 in metres (the fix divisor).
    Returns (cp, cfx, cfz).  Scale-invariance: for geometrically similar meshes whose physical
    coordinates scale by length_m, pts_query is identical, hence predictions are identical.
    """
    pts_query = pts_phys_m / float(length_m)                       # <-- (1) 1 m-reference query scale
    coord_min = stats["coord_min"]; coord_max = stats["coord_max"]
    p_norm = 2.0 * (pts_query - coord_min) / (coord_max - coord_min + 1e-12) - 1.0
    coord_dim = int(model.mlp.layers[0].in_features)
    if coord_dim == 6:
        coords = np.concatenate([p_norm, -nrm], axis=1).astype(np.float32)
    elif coord_dim == 3:
        coords = p_norm.astype(np.float32)
    else:
        raise ValueError(f"Unsupported coord_dim={coord_dim}; expected 3 or 6")
    coords_t = torch.from_numpy(coords).to(device)
    cond_t_base = torch.from_numpy(cond_vec).to(device)
    preds = []
    with torch.no_grad():
        for s in range(0, len(coords), 50000):
            e = min(s + 50000, len(coords))
            cond_t = cond_t_base.unsqueeze(0).expand(e - s, -1)
            preds.append(model(coords_t[s:e], cond_t).detach().cpu().numpy())
    pred_norm = np.concatenate(preds, axis=0)
    pred_phys = pred_norm * stats["output_std"] + stats["output_mean"]
    return pred_phys[:, 0], pred_phys[:, 1], pred_phys[:, 2]


def run_filmnet_on_mesh(model, stats, mesh, cond_vec, device, length_m):
    if not isinstance(mesh, pv.PolyData):
        mesh = mesh.extract_surface()
    mesh = compute_robust_normals(mesh)
    pts = mesh.points.astype(np.float32)
    nrm = mesh.point_data["Normals"].astype(np.float32)
    pts_phys_m = pts / float(OPENVSP_UNIT_DIVISOR)                 # physical metres -> EXPORTED XYZ (preserved)
    cp, cfx, cfz = predict_coefficients(model, stats, pts_phys_m, nrm, cond_vec, device, length_m)
    return pts_phys_m, nrm, cp, cfx, cfz


def write_point_map_csv(path: Path, xyz: np.ndarray, vxyz: np.ndarray):
    out = np.concatenate([xyz, vxyz], axis=1)
    with path.open("w", newline="") as f:
        csv.writer(f).writerows(out.tolist())


def main():
    p = argparse.ArgumentParser(description="FilmNet point-map exporter (V19 campaign copy)")
    p.add_argument("--stl", required=True)
    p.add_argument("--altitude_kft", type=float, required=True)
    p.add_argument("--length_m", type=float, required=True)
    p.add_argument("--kcas", type=float, required=True)
    p.add_argument("--alpha_deg", type=float, required=True)
    for k in ["B1", "B2", "B3", "C2", "C3", "C4", "S1", "S3", "X3"]:
        p.add_argument("--" + k, type=float, required=True)
    p.add_argument("--norm", default=str(DEFAULT_NORM))
    p.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    p.add_argument("--outdir", default=str(SCRIPT_DIR / "outputs"))
    p.add_argument("--tag", default="case")
    args = p.parse_args()

    # Range checks on the originally trained geometry/altitude/length/AoA (unchanged).
    check_range("altitude_kft", args.altitude_kft)
    check_range("length_m", args.length_m)
    check_range("alpha_deg", args.alpha_deg)
    for k in ["B1", "B2", "B3", "C2", "C3", "C4", "S1", "S3"]:
        check_range(k, float(getattr(args, k)))
    x3_norm = normalize_x3_value(float(args.X3))
    check_range("X3", x3_norm)

    stl_path = Path(args.stl); norm_path = Path(args.norm); weights_path = Path(args.weights)
    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)
    for pth, what in [(stl_path, "STL"), (norm_path, "norm stats"), (weights_path, "FilmNet weights")]:
        if not pth.exists():
            raise FileNotFoundError(f"Missing {what}: {pth}")

    # Flight condition from the requested KCAS/altitude/length (the exact physics as before).
    fc = FlightCondition(h=args.altitude_kft * unit("kft"), CAS=args.kcas * unit("knots"),
                         L=args.length_m * unit("m"))
    re_val = float(fc.Re); mach = float(fc.M)

    # (2) Replacement flight-envelope guard: validate the DERIVED Mach against the campaign
    #     envelope (never clip); flag out-of-distribution Re without clipping.
    stats = load_norm_stats(norm_path)
    lo, hi = CAMPAIGN_MACH_RANGE
    if not (lo - MACH_VALIDATE_TOL <= mach <= hi + MACH_VALIDATE_TOL):
        raise ValueError(f"Derived Mach={mach:.5f} (alt={args.altitude_kft}kft, KCAS={args.kcas}) "
                         f"outside campaign envelope [{lo},{hi}] (+/-{MACH_VALIDATE_TOL}); check sampler.")
    re_mu = float(stats["flight_mean"][0]); re_sd = float(stats["flight_std"][0])
    re_z = (re_val - re_mu) / (re_sd + 1e-12)
    re_out_of_training = abs(re_z) > RE_FLAG_ZSCORE
    provenance = dict(fix_id=CAMPAIGN_FIX_ID, tag=args.tag, altitude_kft=args.altitude_kft,
                      length_m=args.length_m, kcas=args.kcas, alpha_deg=args.alpha_deg,
                      derived_mach=mach, reynolds=re_val, reynolds_zscore=re_z,
                      reynolds_out_of_training_flag=bool(re_out_of_training),
                      mach_envelope=list(CAMPAIGN_MACH_RANGE))
    (outdir / f"{args.tag}_flight_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    if re_out_of_training:
        print(f"[flight-flag] Re={re_val:.1f} (z={re_z:.2f}) outside training distribution; "
              f"recorded, NOT clipped.", file=sys.stderr, flush=True)

    geom_for_model = {"B1": args.B1, "B2": args.B2, "B3": args.B3, "C1": C1_FIXED,
                      "C2": args.C2, "C3": args.C3, "C4": args.C4,
                      "S1": args.S1, "S3": args.S3, "X3": x3_norm}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sd = torch.load(weights_path, map_location="cpu")
    if "state_dict" in sd:
        sd = sd["state_dict"]
    arch = infer_arch(sd)
    model = FiLMNet(cond_dim=arch["cond_dim"], coord_dim=arch["coord_dim"], output_dim=arch["output_dim"],
                    hidden_dim=arch["hidden_dim"], num_layers=arch["num_layers"],
                    extra_layers=arch["extra_layers"]).to(device)
    model.load_state_dict(sd, strict=True)
    model.eval()

    mesh = read_stl_robust(stl_path)
    xyz, normals, cp, cfx, cfz = run_filmnet_on_mesh(
        model, stats, mesh, build_cond_vector(stats, re_val, mach, args.alpha_deg, geom_for_model),
        device, length_m=args.length_m)

    v_pressure = -cp[:, None] * normals
    v_fric_x = np.stack([cfx, np.zeros_like(cfx), np.zeros_like(cfx)], axis=1)
    v_fric_z = np.stack([np.zeros_like(cfz), np.zeros_like(cfz), cfz], axis=1)
    v_sum = v_pressure + v_fric_x + v_fric_z
    write_point_map_csv(outdir / f"{args.tag}_pressure_point_map.csv", xyz, v_pressure)
    write_point_map_csv(outdir / f"{args.tag}_friction_x_point_map.csv", xyz, v_fric_x)
    write_point_map_csv(outdir / f"{args.tag}_friction_z_point_map.csv", xyz, v_fric_z)
    write_point_map_csv(outdir / f"{args.tag}_sum_force_point_map.csv", xyz, v_sum)
    # nTop splits stdout into lines and extracts these four filenames by position.
    # Keep the original protocol exactly; diagnostics belong on stderr.
    print("Done. Outputs:")
    print(f" - Pressure CSV: {outdir / f'{args.tag}_pressure_point_map.csv'}")
    print(f" - Friction X CSV: {outdir / f'{args.tag}_friction_x_point_map.csv'}")
    print(f" - Friction Z CSV: {outdir / f'{args.tag}_friction_z_point_map.csv'}")
    print(f" - Summed force CSV: {outdir / f'{args.tag}_sum_force_point_map.csv'}", flush=True)


if __name__ == "__main__":
    main()
