"""PARTE 2: SVM lineal; todos los candidatos se seleccionan por macro-F1 de validación."""
from __future__ import annotations

import time

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from .common import load_data, provenance, read_json, run_dir, write_json
from .evaluation import metrics
from .representations import load_features


def train_baseline(cfg, level):
    df = load_data(cfg)
    train, val = df.split.eq("train"), df.split.eq("validation")
    y = df[f"label_l{level}"].astype(str).to_numpy()
    labels = sorted(set(y))
    model = DummyClassifier(strategy="most_frequent").fit(np.zeros((train.sum(), 1)), y[train])
    score = metrics(y[val], model.predict(np.zeros((val.sum(), 1))), labels)
    folder = run_dir(cfg, f"l{level}_baseline")
    joblib.dump(model, folder / "model.joblib")
    write_json(folder / "manifest.json", {**provenance(cfg), "name": folder.name, "kind": "baseline",
               "representation": "none", "level": level, "validation": score,
               "selected_on": "train_majority", "selected_params": {"strategy": "most_frequent"}})
    print(folder.name, score, flush=True)


def train_classical(cfg, representation, level):
    df = load_data(cfg)
    X, feature_info = load_features(cfg, representation, df)
    train, val = df.split.eq("train").to_numpy(), df.split.eq("validation").to_numpy()
    y = df[f"label_l{level}"].astype(str).to_numpy()
    labels = sorted(set(y))
    rows, best, best_score = [], None, -1.0
    start = time.perf_counter()
    candidates = [(c, w) for c in cfg["classical"]["C"] for w in cfg["classical"]["class_weight"]]
    if level == 1:
        previous = read_json(run_dir(cfg, f"l2_svm_{representation}") / "manifest.json")
        candidates = [(previous["selected_params"]["C"], previous["selected_params"]["class_weight"])]
    for c, weight in candidates:
        scaler = StandardScaler(with_mean=not sparse.issparse(X)) if representation != "tfidf" else "passthrough"
        model = Pipeline([("scale", scaler),
                          ("classifier", LinearSVC(C=c, class_weight=weight, dual="auto", max_iter=10000,
                                                   random_state=cfg["seed"]))])
        model.fit(X[train], y[train])
        score = metrics(y[val], model.predict(X[val]), labels)
        row = {"C": c, "class_weight": weight, **score}
        rows.append(row)
        print(f"L{level} {representation}: {row}", flush=True)
        if score["macro_f1"] > best_score:
            best, best_score, selected = model, score["macro_f1"], row
    folder = run_dir(cfg, f"l{level}_svm_{representation}")
    joblib.dump(best, folder / "model.joblib")
    pd.DataFrame(rows).to_csv(folder / "validation_search.csv", index=False)
    write_json(folder / "manifest.json", {**provenance(cfg), "name": folder.name, "kind": "classical",
               "representation": representation, "level": level, "validation": {k: selected[k] for k in ["accuracy", "macro_f1", "weighted_f1"]},
               "selected_on": "validation_macro_f1", "selected_params": {k: selected[k] for k in ["C", "class_weight"]},
               "training_seconds": time.perf_counter() - start, "l1_reuses_l2_hyperparameters": level == 1,
               "feature_source": feature_info.get("source"), "n_train": int(train.sum()), "n_validation": int(val.sum())})
