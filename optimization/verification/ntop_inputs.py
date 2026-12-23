"""Maps a design (dataset column names) to the nTop input names that the pipeline's staging code takes. Used by build_designs.py."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from common import LAYOUT, PLANFORM, THICKNESS  # noqa: E402

NTOP = dict(c2_over_c1="C2/C1", c3_over_c1="C3/C1", c4_over_c1="C4/C1", b1_over_c1="B1/C1", b2_over_c1="B2/C1", b3_over_c1="B3/C1", x3_over_c1="X3/C1",
            s1="S1", s3="S3", skin_thickness="Skin Thickness", spar_thickness="Spar Thickness", rib_thickness="Rib Thickness",
            fuselage_struct_thickness="Fuselage Struct Thickness", fuselage_struct_width="Fuselage Struct Width", n_of_ribs="# of Ribs",
            front_spar_chord_frac="Front Spar Chord %", rear_spar_chord_frac="Rear Spar Chord %", wingbox_cutout="Wingbox Cutout",
            n_of_fuselage_spars="# of Fuselage Spars", n_of_fuselage_ribs="# of Fuselage Ribs")
INTS = {"n_of_ribs", "n_of_fuselage_spars", "n_of_fuselage_ribs"}


def entry(case, values, role, planform=None, **extra):
    """nTop inputs for one design. values maps dataset column names to values; planform defaults to the case's."""
    num = lambda c, v: int(round(v)) if c in INTS else float(v); pf = planform or case["planform"]
    return dict(case=case["name"], role=role, C1_mm=float(pf["C1_mm"]),
                geometry={NTOP[c]: float(pf[c]) for c in PLANFORM if c != "C1_mm"},
                structure={NTOP[c]: num(c, values[c]) for c in THICKNESS + LAYOUT},
                flight_input=dict(Altitude=case["flight"]["altitude_kft"], Mach=case["flight"]["mach"], AOA=case["flight"]["aoa_deg"], KCAS_expected=case["kcas_kt"]),
                **extra)
