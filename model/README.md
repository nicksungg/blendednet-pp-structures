# Trained surrogate

The surrogate ensemble of the paper, trained on the 13,989 runs of `../dataset/` (`in_training_table`) with the design-grouped split in
`final_model_split` (9,882 training, 2,056 calibration and 2,051 test runs). The two files are attached to the release
[`model-20261118`](https://github.com/nicksungg/blendednet-pp-structures/releases/tag/model-20261118) because they exceed GitHub's 100 MB limit for
files in a repository. They are the files of the paper's final run, unchanged; `SHA256SUMS` holds their checksums.

| File | Size | What it is | Used in the paper for |
|---|---:|---|---|
| `bundle.joblib` | 314 MB | The ensemble as `../optimization/src/train.py` writes it: histogram gradient boosting and extremely randomized trees for airframe mass, payload volume, fuel volume and the four component stresses, the feasibility classifier, the data-support check, and stress upper bounds calibrated on the calibration split. | Table 3 and Fig. 3: accuracy and stress coverage on the held-out test. |
| `bundle_shapecal.joblib` | 316 MB | The same fitted models with the planform-aware stress margins of `../optimization/src/calibrate_shape.py`. | The inverse-design search and its verification (Tables 4 and 5, Figs. 4 to 6). Use this file for design. |

## Download

From the repository root:

```bash
for f in bundle.joblib bundle_shapecal.joblib; do
  curl -L -o model/$f https://github.com/nicksungg/blendednet-pp-structures/releases/download/model-20261118/$f
done
cd model && sha256sum -c SHA256SUMS
```

With the GitHub CLI: `gh release download model-20261118 --repo nicksungg/blendednet-pp-structures --dir model --pattern '*.joblib'`.
A joblib file can run code when it is loaded: load only files whose checksum matches `SHA256SUMS`.

## Use

Python 3.12 with `../optimization/requirements.txt`. The files are scikit-learn 1.9.0 pickles of `surrogate.Bundle`; other library versions may fail to
load them or predict differently.

```python
import sys, joblib
sys.path.insert(0, "optimization/src")                  # surrogate.Bundle and the column names
from common import FEATURES, load_data
b = joblib.load("model/bundle_shapecal.joblib")
x = load_data()[FEATURES].head(3).to_numpy(float)       # the 24 inputs, in the order of common.FEATURES
p = b.predict(x, 0.95)                                  # 0.95: the margin level of the stress upper bounds
p["mass_kg_mean"], p["stress_spar_r20_mpa_upper"], p["p_feasible"], p["ood_ratio"]
```

`predict(x, level)` returns, per row, the ensemble mean (`<output>_mean`) and spread (`<output>_std`) of the seven outputs, the upper bound of each
component stress at that margin level (`stress_<component>_r20_mpa_upper`), the classifier's probability that the design is within the stress
allowable (`p_feasible`), and the data-support ratio (`ood_ratio`, above 1 when the nearest training run is farther away than the check allows). The
search accepts a design when all four upper bounds are at most 335.33 MPa, `p_feasible` is at least 0.8 and `ood_ratio` is at most 1.
`predict_levels(x, levels)` gives the bounds for several margin levels at once.

## Check

```bash
python model/check_model.py
```

loads each downloaded file and compares its predictions on the 2,051 test runs with `../results/surrogate/test_predictions.csv` and its stress
margins with `../results/surrogate/calibration_report.json`. The downloaded search model also returns the paper's search rows: from
`optimization/src`, `LIB_LIMIT=20 OMP_NUM_THREADS=1 python library_search_sizing.py ../../model/bundle_shapecal.joblib RUN/library 16` (about two
minutes) returns the 510 rows of the first 20 case and planform tasks, which are in `../results/search/sizing_all.csv`.

## Rebuilding instead of downloading

`train.py` and `calibrate_shape.py` rebuild both files in under a minute (see `../optimization/README.md`). A rebuild agrees with the downloaded files
to about 12 significant digits in the test errors; the downloaded files are the exact ones behind the paper's numbers.
