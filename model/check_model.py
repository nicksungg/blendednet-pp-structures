"""Checks the downloaded model files against the paper's results.

Each file found in this folder is loaded with the code in ../optimization/src. Its predictions on the paper's held out test (the dataset rows with
final_model_split == "test") must equal ../results/surrogate/test_predictions.csv, and its stress margins must equal
../results/surrogate/calibration_report.json: the margins of the calibration split for bundle.joblib, the planform-aware margins for
bundle_shapecal.joblib. The two files hold the same fitted models, so their predictions agree; only their stress bounds differ, and the stress bounds
in test_predictions.csv are those of bundle.joblib.
usage: python check_model.py   (Python 3.12 with ../optimization/requirements.txt)"""
import json, os, sys
import joblib
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "optimization", "src"))  # the files are pickles of surrogate.Bundle
from common import FEATURES, STRESS, TARGETS, load_data  # noqa: E402
from surrogate import conformal_quantile  # noqa: E402

LEVELS = [0.50, 0.80, 0.90, 0.95, 0.975]; TOL = 1e-9
d = load_data(); test = d[d.final_model_split == "test"]
ref = pd.read_csv(os.path.join(ROOT, "results", "surrogate", "test_predictions.csv"), float_precision="round_trip")
assert (ref["index"].to_numpy() == test["index"].to_numpy()).all(), "the test rows of the dataset and of test_predictions.csv differ"
margins = json.load(open(os.path.join(ROOT, "results", "surrogate", "calibration_report.json")))["log_margin"]
rel = lambda a, b: float(np.max(np.abs(np.asarray(a, float) - np.asarray(b, float)) / np.maximum(np.abs(np.asarray(b, float)), 1e-12)))
found, ok = 0, True
for name, kind in (("bundle.joblib", "base"), ("bundle_shapecal.joblib", "shape")):
    path = os.path.join(HERE, name)
    if not os.path.exists(path):
        print(f"{name}: not in this folder, skipped"); continue
    b = joblib.load(path); p, ub = b.predict_levels(test[FEATURES].to_numpy(float), LEVELS); found += 1
    err = {f"{t} mean": rel(p[f"{t}_mean"], ref[f"{t}_pred"]) for t in TARGETS}
    err["p_feasible"] = rel(p["p_feasible"], ref.p_feasible); err["ood_ratio"] = rel(p["ood_ratio"], ref.ood_ratio)
    err["margins"] = max(abs(conformal_quantile(sc, lv) - margins[str(lv)][t.split("_")[1]][kind]) for lv in LEVELS for t, sc in zip(STRESS, b.cal_scores))
    if kind == "base":
        err["stress bounds"] = max(rel(ub[lv][:, j], ref[f"{t}_upper_{lv}"]) for lv in LEVELS for j, t in enumerate(STRESS))
    worst = max(err, key=err.get); ok &= err[worst] <= TOL
    print(f"{name}: {len(test)} test runs, {len(err)} quantities; largest difference {err[worst]:.1e} ({worst}): " + ("reproduces the paper" if err[worst] <= TOL else "DIFFERS"))
    del b
sys.exit(0 if found and ok else 1)
