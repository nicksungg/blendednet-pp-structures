"""Trains the surrogate once on the design-grouped 70/15/15 split and writes the bundle and the accuracy report.

The split is common.split_table: 20 folds grouped by structural design, 14 for training, 3 for the ensemble weights and calibration residuals, 3 held
out as the test. Later runs whose five sizing dimensions are set separately stay in training. The split must equal the released final_model_split.
usage: train.py OUT_DIR"""
import json, os, sys, time
import joblib
import numpy as np
from common import FEATURES, LIMIT_MPA, STRESS, TARGETS, data_sha256, independent_sizing, load_cases, load_data, split_table, structure_group
import surrogate

LEVELS = [0.50, 0.80, 0.90, 0.95, 0.975]
out = sys.argv[1]; os.makedirs(out, exist_ok=True); t0 = time.time()
d = load_data(); cases = load_cases()
groups = structure_group(d); feasible = (d.stress_area20_max_mpa <= LIMIT_MPA).to_numpy()
split = split_table(d); sized = independent_sizing(d)
assert (split == d.final_model_split.to_numpy()).all(), "the split differs from the released final_model_split"
d.assign(split=split)[["index", "shape_key", "split"]].to_csv(os.path.join(out, "split.csv"), index=False)
assert not set(groups[split == "train"]) & set(groups[split != "train"]), "a structural design crosses the split"
X, Y, S = d[FEATURES].to_numpy(float), d[TARGETS].to_numpy(float), d.stress_area20_max_mpa.to_numpy(float)
tr, ca, te = (split == s for s in ("train", "calibration", "test"))
print(f"split train {tr.sum()} calibration {ca.sum()} test {te.sum()}; feasible share {feasible[tr].mean():.3f} {feasible[ca].mean():.3f} {feasible[te].mean():.3f}; "
      f"runs with separately set sizing dimensions {sized.sum()} ({sized[tr].sum()} in training)", flush=True)

b = surrogate.fit(X[tr], Y[tr], S[tr], X[ca], Y[ca])
print(f"fitted in {time.time() - t0:.0f} s; weights ({', '.join(b.models)}) per target:", dict(zip(TARGETS, b.weights.T.round(3).tolist())), flush=True)
joblib.dump(b, os.path.join(out, "bundle.joblib"), compress=3)

rep = dict(data_sha256=data_sha256(), rows=dict(train=int(tr.sum()), calibration=int(ca.sum()), test=int(te.sum())), sized=int(sized.sum()),
           weights={t: dict(zip(b.models, b.weights[:, i].round(4).tolist())) for i, t in enumerate(TARGETS)}, ood_threshold=b.ood_threshold)
p = b.predict(X[te], 0.975)
def acc(mask):
    r = {}
    for i, t in enumerate(TARGETS):
        y, m = Y[te][mask, i], p[f"{t}_mean"][mask]
        r[t] = dict(n=int(mask.sum()), mae=float(np.abs(m - y).mean()), median_rel_err=float(np.median(np.abs(m - y) / np.maximum(np.abs(y), 1e-9))))
    return r
rep["test_accuracy"] = dict(all=acc(np.ones(te.sum(), bool)))
for c in cases.values():
    m = (d.shape_key.to_numpy()[te] == c["shape_key"])
    if c["shape_key"] not in rep["test_accuracy"] and m.any():
        rep["test_accuracy"][c["shape_key"]] = acc(m)
smax_te = S[te]; rep["coverage"] = {}
for lv in LEVELS:
    q = b.predict(X[te], lv); ub = np.column_stack([q[f"{t}_upper"] for t in STRESS])
    cov = {t: float((Y[te][:, TARGETS.index(t)] <= ub[:, j]).mean()) for j, t in enumerate(STRESS)}
    cov["all_components"] = float((Y[te][:, [TARGETS.index(t) for t in STRESS]] <= ub).all(1).mean())
    accept = (ub <= LIMIT_MPA).all(1) & (q["p_feasible"] >= 0.8) & (q["ood_ratio"] <= 1.0)
    rep["coverage"][str(lv)] = dict(per_component=cov, accepted_share=float(accept.mean()),
                                    false_feasible_rate=float((smax_te[accept] > LIMIT_MPA).mean()) if accept.any() else None)
    print(f"coverage {lv}: {cov}; accepted {accept.mean():.3f}, false feasible {rep['coverage'][str(lv)]['false_feasible_rate']}", flush=True)
cl = p["p_feasible"] >= 0.8
rep["classifier"] = dict(accepted_share=float(cl.mean()), false_feasible_rate=float((smax_te[cl] > LIMIT_MPA).mean()))
rep["ood_test_flagged"] = float((p["ood_ratio"] > 1.0).mean())
rep["train_wall_s"] = round(time.time() - t0)
json.dump(rep, open(os.path.join(out, "report.json"), "w"), indent=1)
for t in TARGETS:
    a = rep["test_accuracy"]["all"][t]; print(f"test {t}: MAE {a['mae']:.4g}, median relative error {a['median_rel_err']:.3%}")
print("classifier", rep["classifier"], "ood flagged", rep["ood_test_flagged"], f"done in {rep['train_wall_s']} s")
