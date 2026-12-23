"""Planform-aware stress margins. Writes BUNDLE_OUT, the search bundle with out-of-planform calibration scores.

5-fold cross-fitting over planforms: the dominant planform stays in training in every fold, and each other planform's rows are predicted by models
fitted without that planform. Each fold model uses 10% of its training designs (grouped by structural design) for its ensemble weights; the runs of
common.independent_sizing stay in the fitting set. Scores are kept for held-out rows at Mach >= MACH_MIN (default 0.40, the Mach number of the slower
of the two stressed benchmark cases, rounded down). The deployed models are unchanged; only their calibration scores are replaced.
usage: [MACH_MIN=m] calibrate_shape.py BUNDLE_IN BUNDLE_OUT"""
import copy, json, os, sys
import joblib
import numpy as np
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from common import FEATURES, STRESS, TARGETS, independent_sizing, load_data, structure_group
import surrogate

src, dst = sys.argv[1], sys.argv[2]
MACH_MIN = float(os.environ.get("MACH_MIN", 0.40))
SI = [TARGETS.index(t) for t in STRESS]
d = load_data(); top = d.shape_key.value_counts().index[0]; sized = independent_sizing(d)
X, Y, S = d[FEATURES].to_numpy(float), d[TARGETS].to_numpy(float), d.stress_area20_max_mpa.to_numpy(float)
other = np.flatnonzero((d.shape_key != top).to_numpy()); groups = structure_group(d)
scores, rows = [], []
for k, (_, held) in enumerate(GroupKFold(n_splits=5).split(other, groups=d.shape_key.to_numpy()[other])):
    held = other[held]; fit = np.setdiff1d(np.arange(len(d)), held)
    tr, ca = next(GroupShuffleSplit(n_splits=1, test_size=0.10, random_state=42 + k).split(fit, groups=groups[fit]))
    tr, ca = np.union1d(tr, ca[sized[fit[ca]]]), ca[~sized[fit[ca]]]
    b = surrogate.fit(X[fit[tr]], Y[fit[tr]], S[fit[tr]], X[fit[ca]], Y[fit[ca]], seed=42)
    keep = held[d.mach.to_numpy()[held] >= MACH_MIN]
    lmean, lstd = b.log_stats(X[keep])
    scores.append((np.log1p(Y[keep][:, SI]) - lmean - b.kappa * lstd).T); rows += keep.tolist()
    print(f"fold {k}: held-out planforms {d.shape_key.iloc[held].nunique()}, rows {len(held)}, scored at Mach >= {MACH_MIN}: {len(keep)}", flush=True)
cal = np.concatenate(scores, axis=1)
base = joblib.load(src)
out = copy.copy(base); out.cal_scores = cal
joblib.dump(out, dst, compress=3)
rep = {"rows": len(rows), "shapes": int(d.shape_key.iloc[rows].nunique()), "members": list(base.models), "mach_min": MACH_MIN, "log_margin": {}}
for lv in (0.5, 0.8, 0.9, 0.95, 0.975):
    rep["log_margin"][str(lv)] = {t.replace("stress_", "").replace("_r20_mpa", ""): dict(base=surrogate.conformal_quantile(base.cal_scores[j], lv), shape=surrogate.conformal_quantile(cal[j], lv))
                                  for j, t in enumerate(STRESS)}
json.dump(rep, open(os.path.splitext(dst)[0] + "_report.json", "w"), indent=1)
for lv, m in rep["log_margin"].items():
    print(f"coverage {lv}: " + ", ".join(f"{c} x{np.exp(v['base']):.2f} -> x{np.exp(v['shape']):.2f}" for c, v in m.items()))
