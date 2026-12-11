"""PARTE 4: métricas comunes, intervalos y comparaciones pareadas."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score


def metrics(y_true, y_pred, labels):
    return {"accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0))}


def per_class(y_true, y_pred, labels, names):
    categories = [names[code] for code in labels]
    report = classification_report(y_true, y_pred, labels=labels, target_names=categories,
                                   output_dict=True, zero_division=0)
    table = pd.DataFrame.from_dict({category: report[category] for category in categories}, orient="index")
    table["support"] = table["support"].astype(int)
    return table


def _fast_scores(y, p, n_classes):
    matrix = np.bincount(y * n_classes + p, minlength=n_classes ** 2).reshape(n_classes, n_classes)
    tp = np.diag(matrix)
    denom = matrix.sum(axis=0) + matrix.sum(axis=1)
    f1 = np.divide(2 * tp, denom, out=np.zeros(n_classes), where=denom != 0)
    return np.array([tp.sum() / len(y), f1.mean()])


def bootstrap(y_true, predictions, labels, groups, n_resamples=2000, seed=42):
    """Bootstrap pareado por grupos de texto. Conserva dependencia entre duplicados.

    Se usa el MISMO remuestreo para todos los modelos. Los intervalos son
    percentiles al 95 %, condicionados al entrenamiento fijo; no miden la
    variabilidad de reentrenar con otras semillas ni corrigen comparación múltiple.
    """
    mapping = {label: i for i, label in enumerate(labels)}
    y = np.array([mapping[str(c)] for c in y_true])
    pred = {name: np.array([mapping[str(c)] for c in p]) for name, p in predictions.items()}
    by_group = pd.Series(np.arange(len(y))).groupby(np.asarray(groups)).apply(list).tolist()
    rng = np.random.default_rng(seed)
    draws = {name: np.empty((n_resamples, 2)) for name in pred}
    for b in range(n_resamples):
        idx = np.concatenate([by_group[i] for i in rng.integers(0, len(by_group), size=len(by_group))])
        for name, p in pred.items():
            draws[name][b] = _fast_scores(y[idx], p[idx], len(labels))
    intervals = {}
    for name, values in draws.items():
        intervals[name] = {metric: np.quantile(values[:, i], [0.025, 0.975]).tolist()
                           for i, metric in enumerate(["accuracy", "macro_f1"])}
    pairs = []
    names = sorted(pred)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            delta = draws[a][:, 1] - draws[b][:, 1]
            low, high = np.quantile(delta, [0.025, 0.975])
            point = metrics(y_true, predictions[a], labels)["macro_f1"] - metrics(y_true, predictions[b], labels)["macro_f1"]
            pairs.append({"a": a, "b": b, "delta_macro_f1_a_minus_b": point,
                          "ci95_low": low, "ci95_high": high,
                          "excludes_zero": bool(low > 0 or high < 0)})
    return intervals, pairs


def error_analysis(df, predictions, level, parents):
    true = df[f"label_l{level}"].astype(str).to_numpy()
    pred = np.asarray(predictions).astype(str)
    wrong = pred != true
    alternatives = df[f"all_l{level}"].tolist()
    valid_alternative = np.array([p in others for p, others in zip(pred, alternatives)]) & wrong
    result = {"n_errors": int(wrong.sum()), "n_errors_in_discarded_labels": int(valid_alternative.sum()),
              "fraction_errors_in_discarded_labels": float(valid_alternative.sum() / wrong.sum()) if wrong.any() else None}
    if level == 2:
        siblings = np.array([parents.get(a) == parents.get(b) for a, b in zip(true, pred)]) & wrong
        result["fraction_errors_same_parent"] = float(siblings.sum() / wrong.sum()) if wrong.any() else None
    return result
