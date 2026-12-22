"""Train the model, measure it on customers it has never seen, and export it.

    python -m churn.train
"""

import json

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from churn.build_demo import build
from churn.data import COUNTRIES, FEATURES, ROOT, TARGET, load, to_matrix
from churn.scorer import MODEL_FILE

SEED = 1
METRICS_FILE = ROOT / "reports" / "metrics.json"


def make_model():
    return GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=3,
        min_samples_leaf=20,
        subsample=0.8,
        random_state=SEED,
    )


def candidates():
    return {
        "Always predict the average": DummyClassifier(),
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression()),
        "Random forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=10, random_state=SEED
        ),
        "Gradient boosting": make_model(),
    }


def best_threshold(y, probability):
    """The cut-off with the best F1 score, the balance of precision and recall."""
    precision, recall, thresholds = precision_recall_curve(y, probability)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return round(float(thresholds[f1[:-1].argmax()]), 2)


def calibration(y, probability, bins=5):
    """Compare predicted and actual churn in equal-sized groups by risk."""
    groups = np.array_split(np.argsort(probability), bins)
    return [
        {
            "predicted": round(float(probability[g].mean()), 3),
            "actual": round(float(y[g].mean()), 3),
        }
        for g in groups
    ]


def evaluate(y, probability, threshold):
    tn, fp, fn, tp = (int(n) for n in confusion_matrix(y, probability >= threshold).ravel())
    return {
        "customers": len(y),
        "churn_rate": round(float(y.mean()), 4),
        "roc_auc": round(float(roc_auc_score(y, probability)), 4),
        "average_precision": round(float(average_precision_score(y, probability)), 4),
        "brier": round(float(brier_score_loss(y, probability)), 4),
        "threshold": threshold,
        "precision": round(tp / (tp + fp), 4),
        "recall": round(tp / (tp + fn), 4),
        "accuracy": round((tp + tn) / len(y), 4),
        "confusion": {
            "left_and_flagged": tp,
            "left_but_missed": fn,
            "stayed_but_flagged": fp,
            "stayed_and_not_flagged": tn,
        },
        "calibration": calibration(y, probability),
    }


def export(model, df, threshold):
    """Describe a fitted model as plain data that scorer.py and scorer.js read."""
    rate = model.learning_rate
    trees = []
    for (estimator,) in model.estimators_:
        t = estimator.tree_
        leaf = t.children_left < 0
        trees.append(
            {
                "feature": np.where(leaf, -1, t.feature).tolist(),
                "threshold": np.where(leaf, 0, t.threshold).tolist(),
                "left": t.children_left.tolist(),
                "right": t.children_right.tolist(),
                "value": np.where(leaf, t.value[:, 0, 0] * rate, 0).tolist(),
                "cover": t.weighted_n_node_samples.tolist(),
            }
        )
    prior = model.init_.class_prior_[1]

    def number(name, integer=True, low=None, high=None):
        return {
            "min": low if low is not None else int(df[name].min()),
            "max": high if high is not None else int(np.ceil(df[name].max())),
            "integer": integer,
        }

    return {
        "features": FEATURES,
        "fields": {
            "age": number("age"),
            "balance": number("balance", integer=False),
            "numofproducts": number("numofproducts"),
            "isactivemember": number("isactivemember"),
            "geography": {"choices": COUNTRIES},
        },
        "threshold": threshold,
        "churn_rate": round(float(df[TARGET].mean()), 4),
        "base": float(np.log(prior / (1 - prior))),
        "trees": trees,
    }


def main():
    df = load()
    train, test = train_test_split(df, test_size=0.2, random_state=SEED, stratify=df[TARGET])
    X, y = to_matrix(train), train[TARGET].to_numpy()
    folds = StratifiedKFold(5, shuffle=True, random_state=SEED)

    # Choices are made by cross-validation on the training customers only.
    comparison = {}
    for name, candidate in candidates().items():
        scores = cross_val_score(candidate, X, y, cv=folds, scoring="roc_auc", n_jobs=-1)
        comparison[name] = {"roc_auc": round(scores.mean(), 4), "std": round(scores.std(), 4)}
        print(f"{name:28} ROC AUC {scores.mean():.3f} (std {scores.std():.3f})")

    held_out = cross_val_predict(make_model(), X, y, cv=folds, method="predict_proba", n_jobs=-1)
    threshold = best_threshold(y, held_out[:, 1])

    model = make_model().fit(X, y)
    result = evaluate(
        test[TARGET].to_numpy(), model.predict_proba(to_matrix(test))[:, 1], threshold
    )
    print(f"\nTest set: {json.dumps(result, indent=2)}")

    METRICS_FILE.write_text(
        json.dumps({"cross_validation": comparison, "test": result}, indent=2) + "\n"
    )
    MODEL_FILE.write_text(json.dumps(export(model, train, threshold), separators=(",", ":")) + "\n")
    build()
    print(f"\nSaved {MODEL_FILE.relative_to(ROOT)}, {METRICS_FILE.relative_to(ROOT)} and the demo.")


if __name__ == "__main__":
    main()
