"""Checks of the pieces the search relies on: the released table and its split, the mapping from search variables to model inputs, the sizing set of
the independent sizing search, and the conformal quantile."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from common import FEATURES, FLIGHT, LIMIT_MPA, PLANFORM, T_MIN, THICKNESS, design_frame, independent_sizing, load_cases, load_data, split_table, structure_group, to_variables
from surrogate import conformal_quantile

CASES = load_cases()


def test_training_table():
    d = load_data(); full = load_data(training_only=False)
    assert len(d) == 13989 and d.shape_key.nunique() == 1369 and len(full) >= len(d)
    assert set(d.final_model_split) == {"train", "calibration", "test"}
    g = structure_group(d)  # no structural design crosses the split
    assert not set(g[d.final_model_split == "train"]) & set(g[d.final_model_split != "train"])
    assert np.allclose(d.u_area20, d.stress_area20_max_mpa / LIMIT_MPA)


def test_split_is_reproduced_and_keeps_separately_sized_runs_in_training():
    d = load_data(); split = split_table(d); sized = independent_sizing(d)
    assert (split == d.final_model_split.to_numpy()).all()
    assert sized.sum() == 306 and (split[sized] == "train").all()
    m = d[THICKNESS].to_numpy(float) / T_MIN
    assert not np.isclose(m[sized], m[sized][:, :1], rtol=1e-6).all(1).any() and (d["index"].to_numpy()[sized] >= 212001).all()


def test_five_cases_and_their_references():
    d = load_data()
    assert list(CASES) == ["case18_real", "case29_band", "case23_band", "case31_band", "case26_band"]
    for c in CASES.values():
        row = d[d["index"] == c["reference"]["index"]]; assert len(row) == 1, c["name"]
        assert abs(float(row.mass_kg.iloc[0]) - c["reference"]["mass_kg"]) < 1e-9 and float(row.u_area20.iloc[0]) <= 1
        back = design_frame(c, to_variables(row))  # every reference is at the lower sizing bounds, so the common scale reproduces it
        assert np.allclose(back.to_numpy(float), row[FEATURES].to_numpy(float), rtol=1e-6, atol=1e-12), c["name"]


def test_design_frame_maps_k_and_fixes_case():
    c = CASES["case18_real"]
    f = design_frame(c, [[2.0, 7, 0.3, 0.6, 0.02, 9, 5]])
    assert list(f.columns) == FEATURES
    assert np.allclose(f[THICKNESS].to_numpy()[0], 2.0 * T_MIN)
    assert all(f[p].iloc[0] == c["planform"][p] for p in PLANFORM) and all(f[q].iloc[0] == c["flight"][q] for q in FLIGHT)
    assert f["n_of_fuselage_ribs"].iloc[0] == 5 and f["wingbox_cutout"].iloc[0] == 0.02


def test_conformal_quantile_finite_sample():
    s = np.arange(1, 101) / 100.0
    assert conformal_quantile(s, 0.9) == np.sort(s)[91]  # level ceil(101 x 0.9) / 100 = 0.91, "higher" rounds up
    assert conformal_quantile(s, 0.999) == 1.0
    rng = np.random.default_rng(0); cal, new = rng.normal(size=4000), rng.normal(size=200000)
    for lv in (0.5, 0.8, 0.975):
        assert abs((new <= conformal_quantile(cal, lv)).mean() - lv) < 0.02
