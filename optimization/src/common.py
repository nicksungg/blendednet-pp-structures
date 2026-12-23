"""Shared definitions for the inverse-design study: data, columns, limits, cases and the mapping between search variables and model inputs."""
import hashlib, json, os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # optimization/
# The released table (dataset/blendednet_structures.csv); set BLENDEDNET_STRUCTURES_DATA to use a copy elsewhere.
DATA = os.environ.get("BLENDEDNET_STRUCTURES_DATA", os.path.join(os.path.dirname(ROOT), "dataset", "blendednet_structures.csv"))
CASES = os.path.join(ROOT, "cases.json")

PLANFORM = ["C1_mm", "c2_over_c1", "c3_over_c1", "c4_over_c1", "b1_over_c1", "b2_over_c1", "b3_over_c1", "x3_over_c1", "s1", "s3"]
FLIGHT = ["altitude_kft", "mach", "aoa_deg"]
THICKNESS = ["skin_thickness", "spar_thickness", "rib_thickness", "fuselage_struct_thickness", "fuselage_struct_width"]
LAYOUT = ["n_of_ribs", "front_spar_chord_frac", "rear_spar_chord_frac", "wingbox_cutout", "n_of_fuselage_spars", "n_of_fuselage_ribs"]
FEATURES = PLANFORM + FLIGHT + THICKNESS + LAYOUT
COMPONENTS = ["spar", "skin", "ribs", "fuselage"]
STRESS = [f"stress_{c}_r20_mpa" for c in COMPONENTS]
TARGETS = ["mass_kg", "payload_volume_m3", "fuel_volume_m3"] + STRESS
LOG_TARGETS = ["mass_kg"] + STRESS

LIMIT_MPA = 503.0 / 1.5  # 7075-T6 yield over the 1.5 safety factor; u = 1
T_MIN = np.array([0.0003, 0.0008, 0.0015, 0.002, 0.001])  # lower bounds, in THICKNESS order
FUSELAGE_RIBS = (3, 5, 7, 9, 11)
# The 7 searched variables: thickness scale k, then LAYOUT. Integers are inclusive ranges.
VARIABLES = [("k", "real", 1.0, 10.0), ("n_of_ribs", "int", 3, 14), ("front_spar_chord_frac", "real", 0.25, 0.35),
             ("rear_spar_chord_frac", "real", 0.55, 0.75), ("wingbox_cutout", "real", 0.01, 0.05),
             ("n_of_fuselage_spars", "int", 3, 12), ("n_of_fuselage_ribs", "odd", 3, 11)]
# Planform bounds of the dataset (the library search picks planforms from the dataset; these bounds are used for Sobol sampling and checks).
SHAPE_VARIABLES = [("C1_mm", "real", 2500.0, 4000.0), ("c2_over_c1", "real", 0.55, 0.85), ("c3_over_c1", "real", 0.18, 0.28), ("c4_over_c1", "real", 0.06, 0.09),
                   ("b1_over_c1", "real", 0.10, 0.20), ("b2_over_c1", "real", 0.05, 0.20), ("b3_over_c1", "real", 0.35, 0.70), ("x3_over_c1", "real", 0.50, 0.65),
                   ("s1", "real", 40.0, 60.0), ("s3", "real", 20.0, 40.0)]
assert [v[0] for v in SHAPE_VARIABLES] == PLANFORM
FLOORS = [0.80, 0.85, 0.90, 0.95, 0.97]  # requirement floors, as fractions of the case reference's volumes and L/D


def data_sha256(path=DATA):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def load_data(path=DATA, training_only=True):
    """The released table. With training_only (the default), the 13,989 runs of the paper's dataset in their original row order, which reproduces
    the splits and fits of the paper; with training_only=False, also the runs analyzed after that table was frozen (verification of search optima)."""
    d = pd.read_csv(path, low_memory=False, float_precision="round_trip")  # exact floats: the fits are sensitive to the last bit through split ties
    if training_only:
        d = d[d.in_training_table.astype(bool)].reset_index(drop=True)
    bad = d[FEATURES + TARGETS + ["stress_area20_max_mpa", "shape_key"]].isna().sum()
    assert not bad.any(), f"missing values: {bad[bad > 0].to_dict()}"
    return d


def load_cases(path=CASES):
    return {c["name"]: c for c in json.load(open(path))}


def variables(shape=False):
    return (SHAPE_VARIABLES if shape else []) + VARIABLES


def design_frame(case, x, shape=False):
    """Rows of FEATURES at a case's flight condition, for 7-variable designs x (n x 7) at the case's planform,
    or with shape=True for 17-variable designs (planform first, then the 7)."""
    x = np.atleast_2d(np.asarray(x, dtype=float))
    if shape:
        f = pd.DataFrame(x[:, :len(PLANFORM)], columns=PLANFORM); x = x[:, len(PLANFORM):]
    else:
        f = pd.DataFrame({c: np.full(len(x), case["planform"][c]) for c in PLANFORM})
    for c in FLIGHT:
        f[c] = case["flight"][c]
    f[THICKNESS] = x[:, :1] * T_MIN
    f[LAYOUT] = x[:, 1:]
    return f[FEATURES]


def to_variables(rows, shape=False):
    """Map dataset rows onto the search variables: k from skin thickness, layout as recorded, and the planform first if shape=True."""
    k = (rows["skin_thickness"].to_numpy() / T_MIN[0]).clip(1.0, 10.0)
    x = np.column_stack([k, rows[LAYOUT].to_numpy(dtype=float)])
    return np.column_stack([rows[PLANFORM].to_numpy(dtype=float), x]) if shape else x


def structure_group(rows):
    """One label per structural design (planform and structure, flight excluded), for the grouped split."""
    return pd.util.hash_pandas_object(rows[PLANFORM + THICKNESS + LAYOUT].round(9), index=False).to_numpy()


def independent_sizing(rows):
    """Later runs whose five sizing multiples are not all equal: the sizing variation stream and the optima of the searches with independent sizing
    (run index 212001 and above). train.py and calibrate_shape.py keep these runs in the fitting set."""
    m = rows[THICKNESS].to_numpy(float) / T_MIN
    return (rows["index"].to_numpy() >= 212001) & ~np.isclose(m, m[:, :1], rtol=1e-6).all(1)


def split_table(rows):
    """The design-grouped 70/15/15 split of train.py: 20 folds stratified by feasibility and grouped by structural design (14 train, 3 calibration,
    3 test), after which the runs of independent_sizing() are moved to train."""
    from sklearn.model_selection import StratifiedGroupKFold
    fold = np.empty(len(rows), dtype=int)
    for i, (_, te) in enumerate(StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=42).split(rows, (rows.stress_area20_max_mpa <= LIMIT_MPA).to_numpy(), structure_group(rows))):
        fold[te] = i
    split = np.where(fold < 14, "train", np.where(fold < 17, "calibration", "test")).astype(object)
    split[independent_sizing(rows)] = "train"
    return split
