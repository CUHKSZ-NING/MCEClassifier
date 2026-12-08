# Meta-Confidence Ensemble (MCE)

MCE tackles multi-label learning when label frequencies are uneven. It iteratively updates confidences on out-of-bag samples and reuses them as features to learn higher-order label relationships. Sparse projection diversifies the base learners, and the prediction stage uses the learned confidences for calibration.

**Paper** · [Exploiting Meta-Learned Confidences for Imbalanced Multilabel Learning](https://doi.org/10.1109/TNNLS.2024.3502442) · *IEEE Transactions on Neural Networks and Learning Systems*, 2025

## Installation

Install directly from GitHub.

```bash
python -m pip install "git+https://github.com/CUHKSZ-NING/MCEClassifier.git"
```

For a local checkout, run this command from the repository root.

```bash
python -m pip install '.'
```

## Quickstart

```python
import random

import numpy as np
from sklearn.datasets import make_multilabel_classification
from sklearn.model_selection import train_test_split

from mce import MCEClassifier

random.seed(7)
np.random.seed(7)

X, y = make_multilabel_classification(
    n_samples=160, n_features=8, n_classes=3, n_labels=1, random_state=7,
)
X_train, X_test, y_train, _ = train_test_split(X, y, test_size=0.25, random_state=7)
model = MCEClassifier(n_estimators=8)
model.fit(X_train, y_train)

predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)
print(predictions.shape, probabilities.shape)
```

Existing scripts can still use `from MCEClassifier import MCEClassifier`.

## Inputs and outputs

- `X` is a dense numeric array. `y` is a binary indicator matrix of shape `(n_samples, n_labels)`.
- `predict_proba(X)` returns positive-class scores with one column per label. `predict(X)` applies a threshold of `0.5` to those scores. Both outputs have shape `(n_samples, n_labels)`.
- The default estimator wraps a decision tree. A custom `base_estimator` must support `fit(X, y)` with multi-label targets and return a two-dimensional `(n_samples, n_labels)` array from `predict_proba(X)`. `n_estimators`, `projection_ratio`, `projection_density`, and `ratio_sampling` control ensemble size, sparse projection, and sampling.

## Reproducing the paper

The repository provides the [MCE implementation](MCEClassifier.py). See the paper for the benchmark datasets, evaluation metrics, and experiment settings. The Quickstart uses fewer estimators than the defaults to demonstrate the API.

## Citation

```bibtex
@article{ning2025mce,
  title = {Exploiting Meta-Learned Confidences for Imbalanced Multilabel Learning},
  author = {Ning, Zhihan and Jiang, Zhixing and Zhang, David},
  journal = {IEEE Transactions on Neural Networks and Learning Systems},
  year = {2025},
  volume = {36},
  number = {6},
  pages = {10242--10256},
  doi = {10.1109/TNNLS.2024.3502442}
}
```

## License

[MIT](LICENSE)
