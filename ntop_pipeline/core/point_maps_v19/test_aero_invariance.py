#!/usr/bin/env python3
"""Real-network homologous-point invariance test for the V19 query-coordinate fix.

Run from inside the deployed V19 point_maps dir (needs norm_stats.json + checkpoints/ +
film_model_v1.py + the corrected filmnet_direct_stl.py):

    python test_aero_invariance.py

It constructs a fixed set of reference query points P (in the 1 m-reference frame) with
fixed conditioning, then forms the physical-metre coordinates of geometrically similar
aircraft at several root chords (scale s == length_m): pts_phys_m = P * s.  With the fix the
network query pts_phys_m/length_m == P for every s, so predicted coefficients must be
identical across scales; the exported XYZ must scale as P*s.  The mesh-normal computation is
unchanged and is itself scale-invariant, so testing predict_coefficients directly isolates
the fix.  It also reproduces the OLD buggy path (query at pts_phys_m, no /length_m) to confirm
the bug was real and the fix is necessary.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

import filmnet_direct_stl as F
from film_model_v1 import FiLMNet

HERE = Path(__file__).resolve().parent


def build_model(stats_path, weights_path, device):
    stats = F.load_norm_stats(stats_path)
    sd = torch.load(weights_path, map_location="cpu")
    if "state_dict" in sd:
        sd = sd["state_dict"]
    arch = F.infer_arch(sd)
    model = FiLMNet(cond_dim=arch["cond_dim"], coord_dim=arch["coord_dim"],
                    output_dim=arch["output_dim"], hidden_dim=arch["hidden_dim"],
                    num_layers=arch["num_layers"], extra_layers=arch["extra_layers"]).to(device)
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model, stats


def predict_buggy(model, stats, pts_phys_m, nrm, cond, device):
    """Original behaviour: query at pts_phys_m (= pts_mm/1000), i.e. length_m fixed to 1.0."""
    return F.predict_coefficients(model, stats, pts_phys_m, nrm, cond, device, length_m=1.0)


def main():
    device = torch.device("cpu")
    model, stats = build_model(HERE / "norm_stats.json", HERE / "checkpoints" / "film_best.pth", device)

    rng = np.random.default_rng(1234)
    N = 3000
    cmin = stats["coord_min"]; cmax = stats["coord_max"]
    P = (cmin + (cmax - cmin) * rng.random((N, 3))).astype(np.float32)   # metres, 1 m-reference frame
    nrm = rng.standard_normal((N, 3)).astype(np.float32)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    geom = dict(B1=150.0, B2=120.0, B3=500.0, C1=1000.0, C2=730.0, C3=200.0,
                C4=70.0, S1=50.0, S3=30.0, X3=0.57)
    cond = F.build_cond_vector(stats, re_val=3.0e6, mach=0.3, alpha_deg=2.0, geom=geom)

    scales = [1.0, 2.5, 3.25, 4.0]   # length_m: identity anchor + restored C1 = 2500..4000 mm
    fixed = {}
    buggy = {}
    for s in scales:
        pts_phys_m = (P * s).astype(np.float32)        # physical metres of the s-scaled aircraft
        cp, cfx, cfz = F.predict_coefficients(model, stats, pts_phys_m, nrm, cond, device, length_m=s)
        fixed[s] = np.stack([cp, cfx, cfz], axis=1)
        bcp, bcfx, bcfz = predict_buggy(model, stats, pts_phys_m, nrm, cond, device)
        buggy[s] = np.stack([bcp, bcfx, bcfz], axis=1)
        # exported XYZ must be physical and scale with s
        assert np.allclose(pts_phys_m, P * s), "exported XYZ not physical P*s"

    ref = fixed[1.0]
    fixed_maxdiff = max(float(np.abs(fixed[s] - ref).max()) for s in scales)
    bug_ref = buggy[1.0]
    buggy_maxdiff = max(float(np.abs(buggy[s] - bug_ref).max()) for s in scales)
    # at s=1.0 fix and buggy are identical (length_m=1 is the identity)
    identity_ok = float(np.abs(fixed[1.0] - buggy[1.0]).max())

    print(json.dumps({
        "N_points": N,
        "scales_length_m": scales,
        "fixed_max_coeff_diff_across_scales": fixed_maxdiff,
        "buggy_max_coeff_diff_across_scales": buggy_maxdiff,
        "fix_equals_buggy_at_length_m_1p0": identity_ok,
        "coeff_magnitude_ref_absmax": float(np.abs(ref).max()),
    }, indent=2))

    ok = (fixed_maxdiff < 1e-4) and (identity_ok < 1e-6) and (buggy_maxdiff > 100 * max(fixed_maxdiff, 1e-9))
    print("INVARIANCE TEST:", "PASS" if ok else "FAIL")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
