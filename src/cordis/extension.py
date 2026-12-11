"""PARTE 1, EXTENSIÓN: texto vs. metadatos vs. combinación, con regresión logística."""
import time

import joblib
import pandas as pd
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from .common import load_data, provenance, run_dir, write_json
from .evaluation import metrics
from .part1_data import metadata_features
from .representations import load_features


def metadata_pipeline():
    numeric = ["log_cost", "log_contribution", "duration_days", "n_countries"]
    return ColumnTransformer([
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                              ("scale", StandardScaler())]), numeric),
        ("country", OneHotEncoder(handle_unknown="ignore"), ["coordinatorCountry"])
    ], sparse_threshold=1.0)


def train_extension(cfg, level, modes=("text", "metadata", "combined")):
    df = load_data(cfg)
    train, val = df.split.eq("train").to_numpy(), df.split.eq("validation").to_numpy()
    y = df[f"label_l{level}"].astype(str).to_numpy()
    labels = sorted(set(y))
    meta = metadata_features(df)
    preprocessor = metadata_pipeline()
    preprocessor.fit(meta.loc[train])
    M = sparse.csr_matrix(preprocessor.transform(meta), dtype="float32")
    T, _ = load_features(cfg, "tfidf", df)
    # Los tres experimentos usan el mismo algoritmo y búsqueda de C.
    # La ponderación entre bloques también se selecciona SOLO con validación.
    for mode in modes:
        start = time.perf_counter()
        best, best_score, rows = None, -1.0, []
        for weight in ([0.3, 1.0, 3.0] if mode == "combined" else [1.0]):
            X = T if mode == "text" else M if mode == "metadata" else sparse.hstack([T, M * weight], format="csr")
            for c in [0.1, 1.0, 3.0]:
                model = LogisticRegression(C=c, solver="lbfgs", max_iter=1200, random_state=cfg["seed"])
                # Evita que BLAS lance más hilos que núcleos disponibles.
                with threadpool_limits(limits=cfg["torch_threads"], user_api="blas"):
                    model.fit(X[train], y[train])
                score = metrics(y[val], model.predict(X[val]), labels)
                row = {"C": c, "metadata_weight": weight, **score}
                rows.append(row)
                print(f"Extensión L{level} {mode}: {row}", flush=True)
                if score["macro_f1"] > best_score:
                    best, best_score, selected = model, score["macro_f1"], row
        folder = run_dir(cfg, f"l{level}_extension_{mode}")
        joblib.dump({"model": best, "metadata_preprocessor": preprocessor,
                     "mode": mode, "metadata_weight": selected["metadata_weight"]}, folder / "model.joblib")
        pd.DataFrame(rows).to_csv(folder / "validation_search.csv", index=False)
        write_json(folder / "manifest.json", {**provenance(cfg), "name": folder.name, "kind": "extension",
                   "representation": mode, "level": level, "selected_on": "validation_macro_f1",
                   "validation": {k: selected[k] for k in ["accuracy", "macro_f1", "weighted_f1"]},
                   "selected_params": {k: selected[k] for k in ["C", "metadata_weight"]},
                   "training_seconds": time.perf_counter() - start})
