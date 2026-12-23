"""The lift-to-drag surrogate (vendor/ld_surrogate, unmodified; hashes in SHA256SUMS), at a case's flight condition for any planform."""
import os, sys
import numpy as np
from common import ROOT
sys.path.insert(0, os.path.join(ROOT, "vendor", "ld_surrogate"))
import flight_conversion as FC  # noqa: E402
import predict_ld as PL  # noqa: E402

NTOP = {"B1/C1": "b1_over_c1", "B2/C1": "b2_over_c1", "B3/C1": "b3_over_c1", "C2/C1": "c2_over_c1", "C3/C1": "c3_over_c1", "C4/C1": "c4_over_c1",
        "S1": "s1", "S3": "s3", "X3/C1": "x3_over_c1", "C1": "C1_mm"}


def ld_batch(case, planform):
    """L/D for rows of a DataFrame holding the PLANFORM columns, at the case's altitude, KCAS and AoA."""
    x = np.column_stack([planform[NTOP[k]].to_numpy(float) for k in PL.GEOM_KEYS])
    f = case["flight"]
    return PL.predict_ld_batch(x, f["altitude_kft"], case["kcas_kt"], f["aoa_deg"])


def range_warnings(case, c1_mm):
    f = case["flight"]
    return FC.check_ranges(FC.convert(f["altitude_kft"], case["kcas_kt"], f["aoa_deg"], C1_mm=c1_mm))
