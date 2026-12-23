"""The surrogate ensemble for 7 targets, with one conformal stress upper bound per component.

Two members, histogram gradient boosting and extremely randomized trees, are fitted to the training rows and weighted per target by their inverse
mean absolute error on the calibration rows. Calibration residuals are kept, so the bound can be evaluated at any coverage level without refitting."""
from dataclasses import dataclass
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from common import LIMIT_MPA, LOG_TARGETS, STRESS, TARGETS

LOG = np.array([t in LOG_TARGETS for t in TARGETS])
SI = [TARGETS.index(t) for t in STRESS]


def to_model(y):
    y = np.array(y, dtype=float); y[:, LOG] = np.log1p(np.maximum(y[:, LOG], 0.0)); return y


def from_model(y):
    y = np.array(y, dtype=float); y[:, LOG] = np.expm1(y[:, LOG]); return np.maximum(y, 0.0)


def conformal_quantile(scores, coverage):
    """Finite-sample split-conformal upper quantile. The quantile is not floored at zero, so low coverage levels are reachable."""
    n = len(scores); level = min(1.0, np.ceil((n + 1) * coverage) / n)
    return float(np.quantile(scores, level, method="higher"))


@dataclass
class Bundle:
    models: dict
    weights: np.ndarray  # (models, targets), inverse calibration MAE
    classifier: object
    ood_scaler: object
    ood_nn: object
    ood_threshold: float
    kappa: float
    cal_scores: np.ndarray  # (components, calibration rows), log residual beyond mean + kappa x spread

    def set_jobs(self, n):
        self.models["gradient_boosting"].n_jobs = n; self.models["extra_trees"].n_jobs = n; self.ood_nn.n_jobs = n

    def log_stats(self, x):
        """Weighted log1p mean and spread of each component stress over the ensemble, as used for the bounds."""
        nat = np.stack([from_model(m.predict(np.asarray(x, dtype=float))) for m in self.models.values()])
        logs = np.log1p(nat[:, :, SI]); lw = self.weights[:, None, SI]
        lmean = (lw * logs).sum(0); return lmean, np.sqrt(np.maximum((lw * (logs - lmean) ** 2).sum(0), 0.0))

    def predict_levels(self, x, levels):
        """predict() for several coverage levels at once: members are evaluated once; returns the shared outputs plus {level: (rows x components) bounds}."""
        out = self.predict(x, levels[0]); lmean, lstd = self.log_stats(x)
        ub = {lv: np.column_stack([np.expm1(lmean[:, j] + self.kappa * lstd[:, j] + conformal_quantile(s, lv)) for j, s in enumerate(self.cal_scores)]) for lv in levels}
        return out, ub

    def predict(self, x, coverage):
        """Mean, spread and per-component stress upper bounds at one coverage level, plus classifier probability and data-support ratio."""
        x = np.asarray(x, dtype=float)
        nat = np.stack([from_model(m.predict(x)) for m in self.models.values()]); w = self.weights[:, None, :]  # (models, rows, targets)
        mean = np.maximum((w * nat).sum(0), 0.0); std = np.sqrt(np.maximum((w * (nat - mean) ** 2).sum(0), 0.0))
        logs = np.log1p(nat[:, :, SI]); lw = self.weights[:, None, SI]
        lmean = (lw * logs).sum(0); lstd = np.sqrt(np.maximum((lw * (logs - lmean) ** 2).sum(0), 0.0))
        q = np.array([conformal_quantile(s, coverage) for s in self.cal_scores])
        mean[:, SI] = np.expm1(lmean)
        out = {f"{t}_mean": mean[:, i] for i, t in enumerate(TARGETS)}
        out.update({f"{t}_std": std[:, i] for i, t in enumerate(TARGETS)})
        out.update({f"{t}_upper": np.expm1(lmean[:, j] + self.kappa * lstd[:, j] + q[j]) for j, t in enumerate(STRESS)})
        out["p_feasible"] = self.classifier.predict_proba(x)[:, 1]
        out["ood_ratio"] = self.ood_nn.kneighbors(self.ood_scaler.transform(x), return_distance=True)[0][:, 0] / max(self.ood_threshold, np.finfo(float).eps)
        return out


def fit(x_tr, y_tr, smax_tr, x_cal, y_cal, *, seed=42, kappa=1.0):
    """Fit the regressors, the classifier and the data-support gate; keep calibration residuals for the stress bounds."""
    models = dict(
        gradient_boosting=MultiOutputRegressor(HistGradientBoostingRegressor(learning_rate=0.06, max_iter=400, max_leaf_nodes=31, min_samples_leaf=18,
                                                                             l2_regularization=0.1, early_stopping=True, random_state=seed), n_jobs=-1),
        extra_trees=ExtraTreesRegressor(n_estimators=500, min_samples_leaf=2, max_features=0.9, n_jobs=-1, random_state=seed))
    sw = 1.0 + 4.0 * np.exp(-np.abs(smax_tr - LIMIT_MPA) / 125.0)
    ytm = to_model(y_tr); cal = []
    for m in models.values():
        m.fit(x_tr, ytm, sample_weight=sw)
        cal.append(from_model(m.predict(x_cal)))
    cal = np.stack(cal)
    err = np.abs(cal - y_cal[None]).mean(1)
    inv = 1.0 / np.maximum(err, 1e-12); weights = inv / inv.sum(0, keepdims=True)
    logs = np.log1p(cal[:, :, SI]); lw = weights[:, None, SI]
    lmean = (lw * logs).sum(0); lstd = np.sqrt(np.maximum((lw * (logs - lmean) ** 2).sum(0), 0.0))
    scores = (np.log1p(y_cal[:, SI]) - lmean - kappa * lstd).T
    clf = HistGradientBoostingClassifier(learning_rate=0.06, max_iter=400, max_leaf_nodes=31, min_samples_leaf=18, l2_regularization=0.1,
                                         early_stopping=True, random_state=seed).fit(x_tr, smax_tr <= LIMIT_MPA)
    sc = StandardScaler().fit(x_tr); nn = NearestNeighbors(n_neighbors=1, n_jobs=-1).fit(sc.transform(x_tr))
    thr = float(np.quantile(nn.kneighbors(sc.transform(x_cal), return_distance=True)[0][:, 0], 0.95))
    return Bundle(models, weights, clf, sc, nn, thr, kappa, scores)
