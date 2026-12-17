"""Recent-history occurrence forecast with a learned two-group risk split.

Fit a Gini decision stump to earlier complete two-year occurrence targets;
convert probability to expected reports using training-only positive severity.
"""

import numpy as np
from sklearn.tree import DecisionTreeClassifier


def recent_features(counts, cutoff):
    lag = counts.reindex(columns=range(cutoff - 3, cutoff), fill_value=0).to_numpy(
        float
    )
    return np.column_stack([lag, lag.sum(axis=1), (lag > 0).sum(axis=1)])


def predict(counts, cutoff, *, depth=1, train_mask=None):
    if cutoff < 2017:
        raise ValueError("recent hurdle needs forecast cutoff 2017 or later")
    mask = (
        np.ones(len(counts), dtype=bool)
        if train_mask is None
        else np.asarray(train_mask, bool)
    )
    if mask.shape != (len(counts),) or not mask.any():
        raise ValueError("train_mask must select at least one aligned segment")
    origins = list(range(max(2014, cutoff - 5), cutoff - 1))
    X = np.concatenate([recent_features(counts, t)[mask] for t in origins])
    y = np.concatenate(
        [
            counts.reindex(columns=[t, t + 1], fill_value=0)
            .sum(axis=1)
            .to_numpy(float)[mask]
            for t in origins
        ]
    )
    positive = y > 0
    if not positive.any():
        return np.zeros(len(counts)), {"training_origins": origins, "constant": True}
    severity = float(y[positive].mean())
    if positive.all():
        return np.full(len(counts), severity), {
            "training_origins": origins,
            "constant": True,
        }
    fitted = DecisionTreeClassifier(
        max_depth=depth, min_samples_leaf=20, random_state=731
    ).fit(X, positive)
    probability = fitted.predict_proba(recent_features(counts, cutoff))[:, 1]
    details = {
        "training_origins": origins,
        "last_training_target_year": cutoff - 1,
        "feature_names": [
            "count_lag3",
            "count_lag2",
            "count_lag1",
            "recent3_total",
            "recent3_positive_years",
        ],
        "split_features": fitted.tree_.feature.tolist(),
        "split_thresholds": fitted.tree_.threshold.tolist(),
        "positive_severity": severity,
        "depth": depth,
        "min_samples_leaf": 20,
    }
    return severity * probability, details


def recent_tier(counts, cutoff):
    """Flag segments with at least two reports in the last three calendar years."""
    return (recent_features(counts, cutoff)[:, 3] >= 2).astype(float)
