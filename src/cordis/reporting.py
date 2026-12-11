"""PARTE 4: evaluación final bloqueada y generación de un informe con evidencia."""
from __future__ import annotations

import os
import re
import textwrap
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import confusion_matrix

from .common import ROOT, check_fingerprint, load_data, read_json, sha256, write_json
from .evaluation import bootstrap, error_analysis, metrics, per_class
from .exploration import savefig
from .part1_data import metadata_features
from .representations import load_features


def expected_runs():
    names = []
    for level in [2, 1]:
        names += [f"l{level}_baseline", f"l{level}_finetune"]
        names += [f"l{level}_{kind}_{rep}" for kind in ["svm", "mlp"] for rep in ["tfidf", "word2vec", "contextual"]]
        names += [f"l{level}_extension_{mode}" for mode in ["text", "metadata", "combined"]]
    return names


def infer(cfg, folder, manifest, df):
    mask = df.split.eq("test").to_numpy()
    kind = manifest["kind"]
    if kind == "baseline":
        return joblib.load(folder / "model.joblib").predict(np.zeros((mask.sum(), 1)))
    if kind == "classical":
        X, _ = load_features(cfg, manifest["representation"], df)
        return joblib.load(folder / "model.joblib").predict(X[mask])
    if kind == "extension":
        saved = joblib.load(folder / "model.joblib")
        mode = saved["mode"]
        if mode != "metadata":
            T, _ = load_features(cfg, "tfidf", df)
            T = T[mask]
        if mode != "text":
            meta = metadata_features(df.loc[mask])
            M = sparse.csr_matrix(saved["metadata_preprocessor"].transform(meta), dtype=np.float32)
        X = T if mode == "text" else M if mode == "metadata" else sparse.hstack([T, M * saved["metadata_weight"]], format="csr")
        return saved["model"].predict(X)
    if kind == "mlp":
        from .part3_neural import infer_neural
        return infer_neural(cfg, folder, manifest, df)
    if kind == "finetune":
        from .part4_finetune import infer_finetune
        return infer_finetune(cfg, folder, manifest, df)
    raise ValueError(f"Tipo desconocido: {kind}")


def freeze_evaluation_plan(cfg, manifests):
    """Fija candidatos y mejor configuración por VALIDACIÓN antes de predecir test."""
    model_files = []
    for manifest in manifests:
        model_files.extend(p for p in manifest.parent.rglob("*") if p.is_file()
                           and p.suffix in [".joblib", ".pt", ".safetensors"])
    features = [p for p in (cfg["artifacts_dir"] / "features").rglob("*")
                if p.is_file() and p.suffix in [".npy", ".npz", ".json"]]
    plan = {"dataset_sha256": sha256(cfg["processed_dir"] / "projects.jsonl"),
            "manifest_sha256": {p.parent.name: sha256(p) for p in manifests},
            "artifact_sha256": {str(p.relative_to(cfg["artifacts_dir"])): sha256(p) for p in sorted(model_files + features)},
            "selection": {}}
    for level in [2, 1]:
        candidates = [read_json(p) for p in manifests if read_json(p)["level"] == level
                      and read_json(p)["kind"] in ["classical", "mlp", "finetune"]]
        best = max(candidates, key=lambda m: m["validation"]["macro_f1"])
        plan["selection"][str(level)] = best["name"]
    path = cfg["results_dir"] / "evaluation_plan.json"
    if path.exists() and read_json(path) != plan:
        raise ValueError("El test ya se abrió con otros candidatos. No sobrescribas la evaluación para afinar usando test.")
    write_json(path, plan)
    return plan


def evaluate(cfg):
    df = load_data(cfg)
    test = df.loc[df.split.eq("test")].reset_index(drop=True)
    taxonomy = read_json(cfg["processed_dir"] / "taxonomy.json")
    manifests = [cfg["artifacts_dir"] / "runs" / name / "manifest.json" for name in expected_runs()]
    missing = [p.parent.name for p in manifests if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Faltan experimentos. No se abre test todavía: {missing}")
    for path in manifests:
        check_fingerprint(cfg, read_json(path))
    plan = freeze_evaluation_plan(cfg, manifests)
    scores, all_pred, errors = [], {1: {}, 2: {}}, {}
    public = cfg["results_dir"]
    (public / "per_class").mkdir(exist_ok=True)
    (public / "figures").mkdir(exist_ok=True)
    for path in manifests:
        manifest = read_json(path)
        name, level = manifest["name"], manifest["level"]
        prediction_file = path.parent / "test_predictions.csv"
        if prediction_file.exists():
            stored = pd.read_csv(prediction_file, dtype=str)
            if stored.projectID.tolist() != test.projectID.tolist():
                raise ValueError("Predicciones guardadas desalineadas")
            pred = stored.prediction.to_numpy()
        else:
            pred = np.asarray(infer(cfg, path.parent, manifest, df)).astype(str)
            pd.DataFrame({"projectID": test.projectID, "prediction": pred}).to_csv(prediction_file, index=False)
        y = test[f"label_l{level}"].astype(str).to_numpy()
        labels = taxonomy[f"l{level}"]
        score = metrics(y, pred, labels)
        scores.append({"name": name, "level": level, "kind": manifest["kind"],
                       "representation": manifest["representation"], "validation_macro_f1": manifest["validation"]["macro_f1"],
                       **score})
        all_pred[level][name] = pred
        per_class(y, pred, labels, taxonomy["names"]).to_csv(public / "per_class" / f"{name}.csv", index_label="category")
        errors[name] = error_analysis(test, pred, level, taxonomy["parents"])
        print("Test", name, score, flush=True)
    confidence, pairs = {}, []
    for level in [2, 1]:
        y = test[f"label_l{level}"].astype(str).to_numpy()
        intervals, comparisons = bootstrap(y, all_pred[level], taxonomy[f"l{level}"], test.text_group,
                                           cfg["bootstrap_resamples"], cfg["seed"])
        confidence.update(intervals)
        pairs.extend([{**row, "level": level} for row in comparisons])
        best_name = plan["selection"][str(level)]
        _confusion_plot(y, all_pred[level][best_name], taxonomy[f"l{level}"], taxonomy["names"],
                        public / "figures" / f"confusion_l{level}.png", best_name)
        wrong = test.loc[all_pred[level][best_name] != y, ["projectID", "title", "summary", f"label_l{level}"]].head(20).copy()
        idx = np.flatnonzero(all_pred[level][best_name] != y)[:20]
        wrong["prediction"] = all_pred[level][best_name][idx]
        wrong["summary_excerpt"] = wrong.summary.str[:350]
        wrong.drop(columns="summary").to_csv(public / f"error_examples_l{level}.csv", index=False)
    for score in scores:
        low, high = confidence[score["name"]]["macro_f1"]
        score.update({"macro_f1_ci95_low": low, "macro_f1_ci95_high": high})
    pd.DataFrame(scores).to_csv(public / "metrics.csv", index=False)
    pd.DataFrame(pairs).to_csv(public / "paired_comparisons.csv", index=False)
    write_json(public / "confidence_intervals.json", confidence)
    write_json(public / "error_analysis.json", errors)
    _comparison_plot(pd.DataFrame(scores), public / "figures")
    _training_plots(cfg, manifests)
    print("Evaluación final completada; candidatos fijados en evaluation_plan.json", flush=True)


def _confusion_plot(y, pred, labels, names, path, model_name):
    cm = confusion_matrix(y, pred, labels=labels, normalize="true")
    size = 15 if len(labels) > 10 else 8
    plt.figure(figsize=(size, size))
    plt.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    plt.colorbar(label="Fracción de cada clase real", shrink=0.6)
    tick_names = [textwrap.fill(names[c], 25) for c in labels]
    plt.xticks(range(len(labels)), tick_names, rotation=90, fontsize=6 if len(labels) > 10 else 9)
    plt.yticks(range(len(labels)), tick_names, fontsize=6 if len(labels) > 10 else 9)
    plt.xlabel("Predicción")
    plt.ylabel("Etiqueta real")
    plt.title(f"Matriz de confusión normalizada: {model_name}\nModelo elegido por validación")
    savefig(path)


def _comparison_plot(scores, figures):
    for level in [2, 1]:
        rows = scores[scores.level.eq(level)].sort_values("validation_macro_f1", ascending=True)
        plt.figure(figsize=(10, 6))
        errors = np.vstack([rows.macro_f1 - rows.macro_f1_ci95_low, rows.macro_f1_ci95_high - rows.macro_f1])
        plt.barh(rows.name, rows.macro_f1, xerr=np.maximum(errors, 0), color="#356e9e", capsize=3)
        plt.xlim(0, 1)
        plt.xlabel("Macro-F1 en test e intervalo bootstrap al 95 %")
        plt.title(f"Nivel {level}: orden definido por validación")
        savefig(figures / f"comparison_l{level}.png")


def _training_plots(cfg, manifests):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for path in manifests:
        curves = path.parent / "learning_curves.csv"
        if curves.exists() and read_json(path)["level"] == 2:
            df = pd.read_csv(curves)
            group = "dropout" if "dropout" in df else "learning_rate"
            for value, rows in df.groupby(group):
                label = f"{path.parent.name}, {group}={value}"
                axes[0].plot(rows.epoch, rows.train_loss, label=label)
                axes[1].plot(rows.epoch, rows.macro_f1, label=label)
    axes[0].set(xlabel="Época", ylabel="Pérdida de entrenamiento")
    axes[1].set(xlabel="Época", ylabel="Macro-F1 de validación")
    axes[1].legend(fontsize=6, loc="best")
    savefig(cfg["results_dir"] / "figures" / "learning_curves.png")


def md_table(rows, columns):
    header = "| " + " | ".join(columns) + " |\n| " + " | ".join(["---"] * len(columns)) + " |\n"
    return header + "\n".join("| " + " | ".join(str(row[col]) for col in columns) + " |" for row in rows)


def render_report(cfg):
    """El README es el informe; las instrucciones de ejecución están en docs/USO.md."""
    output = cfg["results_dir"]
    audit = read_json(output / "data_audit.json")
    eda = read_json(output / "eda_summary.json")
    available = (output / "metrics.csv").exists()
    results = pd.read_csv(output / "metrics.csv") if available else None
    variables = [
        {"Variable": f"`{name}`", "Tipo": f"`{dtype}`", "Valores ausentes": audit["missing_values_raw"][name]}
        for name, dtype in audit["dtypes_raw"].items()
    ]
    paragraphs = [
        "# Clasificación temática de proyectos H2020 con CORDIS",
        "Proyecto final de Tratamiento de Datos.",
        "## Organización del código",
        "Desde `run.py` se ejecutan la preparación de datos, el entrenamiento y la evaluación. "
        "El código de cada etapa está en `src/cordis/`. Las instrucciones y las dependencias se recogen en la [guía de ejecución](docs/USO.md).",
        "## Problema y etiquetas",
        "Se predice una única categoría EuroSciVoc de segundo nivel a partir del resumen original en inglés. Se recorre la lista en orden y se toma el primer término con ancestro válido de nivel 2. Se guardan también sus alternativas y el ancestro de nivel 1 para analizar ambigüedad y granularidad.",
        f"De {audit['raw_projects']:,} proyectos y {audit['raw_columns']} variables se conservan **{audit['model_projects']:,}** ({audit['label_retention_percent']:.4f} %), con **{audit['n_classes_l2']} clases de nivel 2** y **{audit['n_classes_l1']} de nivel 1**. Se excluyen {audit['discarded_no_valid_l2']} sin etiqueta válida y {audit['discarded_empty_summary']} sin texto. [Auditoría completa](results/data_audit.json).",
        f"El punto de control se reconcilia con la regla escrita. Al mirar solo el primer código se conservan {audit['first_code_only_valid_projects']:,} proyectos ({audit['first_code_only_retention_percent']:.4f} %). Al recorrer la lista hasta el primer código con nivel 2 se recuperan {audit['recovered_by_first_valid_rule']} adicionales. La taxonomía suministrada tiene {audit['taxonomy_rows']:,} filas y {audit['taxonomy_missing_codes']} códigos ausentes.",
        f"Entre los proyectos utilizados, el {100*audit['single_l2_fraction']:.2f} % tiene una única categoría distinta de nivel 2 y el {100*audit['single_l1_fraction']:.2f} % una única raíz. La etiqueta única simplifica un fenómeno multitemático y limita la interpretación del error.",
        "## Exploración",
        f"La clase mayoritaria es **{eda['majority_class_l2']}**, con el {100*eda['majority_fraction_dataset']:.2f} % del conjunto. La relación entre la mayor y la menor clase es {eda['largest_smallest_class_ratio']:.1f}:1. La menor tiene {eda['smallest_class']['count']} proyectos. Esta desigualdad justifica dar prioridad a macro-F1 y al desglose por clase.",
        "![Distribución de categorías](results/figures/classes_l2.png)",
        f"La mediana de longitud es {eda['word_count']['50%']:.0f} palabras y el percentil 95, {eda['word_count']['95%']:.0f}. El análisis de términos y los ejemplos se obtienen únicamente de entrenamiento.",
        "![Longitud de resúmenes](results/figures/summary_length.png)",
        "![Proyectos por año](results/figures/projects_year.png)",
        "![Proyectos por país coordinador](results/figures/projects_country.png)",
        "![Nube de palabras de entrenamiento](results/figures/wordcloud.png)",
        "[Términos frecuentes](results/frequent_terms.csv) y [ejemplos por clase](results/training_examples.csv).",
        "### Variables y valores ausentes del Excel",
        md_table(variables, ["Variable", "Tipo", "Valores ausentes"]),
        "Cuando falta una fecha, la duración del proyecto queda como dato ausente. En la extensión, ese valor se imputa con la mediana de entrenamiento.",
        "## Protocolo experimental",
        f"Semilla {cfg['seed']}. Partición por grupos de resumen normalizado: **{audit['split_counts']['train']} entrenamiento**, **{audit['split_counts']['validation']} validación**, **{audit['split_counts']['test']} test**, aproximadamente 70/15/15. Los {audit['duplicate_text_extra_rows']} registros adicionales con texto repetido se mantienen en el mismo grupo; {audit['duplicate_text_groups_with_conflicting_labels']} grupos tienen etiquetas diferentes. Se estratifica por la primera etiqueta del grupo. [Distribución por partición](results/class_distribution.csv).",
        "Vocabulario, IDF, Word2Vec, SVD, imputación y escalado se ajustan solo con entrenamiento. Se eligen C, ponderación de clases, dropout, learning rate y época por macro-F1 de validación. Se conserva el modelo que mejor rindió en validación. El test se abre una vez fijadas todas las configuraciones. El [plan de evaluación](results/evaluation_plan.json) registra las huellas de los datos y de los modelos seleccionados.",
        "## Representaciones y modelos",
        "**TF-IDF:** minúsculas, tokens alfabéticos de más de dos letras, stopwords inglesas de Scikit-learn y stemming Snowball. Unigramas y bigramas, `min_df=3`, `max_df=0.8`, máximo 30.000 características, TF sublineal y normalización L2. Matriz dispersa.",
        "**Word2Vec.** Entrenamos skip-gram con 200 dimensiones, ventana de 5, mínimo 3 apariciones y 10 épocas. "
        "Usamos una hebra y un hash estable para reproducir los resultados. El vector del documento es la media de los vectores "
        "de sus palabras conocidas. Si ninguna está en el vocabulario, se usa un vector de ceros. El escalado se ajusta con entrenamiento.",
        f"**BERT congelado.** Usamos `{cfg['contextual']['model']}` sobre el resumen original. "
        "Promediamos los vectores de los tokens del texto y excluimos los tokens de relleno y los especiales. "
        f"La entrada conserva los primeros {cfg['contextual']['max_length']} tokens. Usamos un modelo compacto para poder ejecutarlo en CPU.",
        "**SVM lineal:** mismo algoritmo sobre las tres representaciones; C en {0.1, 1, 3} y pesos {sin ponderar, balanced}. **MLP propia:** capa oculta de 128 unidades, ReLU, dropout {0.2, 0.4}, AdamW, lr 0.001, máximo 25 épocas y paciencia 4. Cross-entropy con pesos de frecuencia inversa a raíz cuadrada. Para TF-IDF se aplica SVD de 128 componentes ajustada en entrenamiento, seguida de escalado: esta reducción es parte de la configuración neuronal y debe considerarse al comparar con SVM.",
        "**Fine-tuning:** mismo encoder preentrenado, ahora con todos sus pesos entrenables y una cabeza multiclase. Por presupuesto de CPU se retienen los primeros 128 tokens, frente a 512 en extracción congelada. AdamW, tasas de aprendizaje constantes {1e-4, 3e-4}, batch 32, máximo 2 épocas por candidato, paciencia 2, entropía cruzada sin ponderar las clases y gradientes recortados a norma 1. Se conservan el modelo y la época con mejor validación. Para el control de nivel 1 se reutiliza la tasa de aprendizaje de nivel 2 y se vuelve a entrenar con seis clases.",
    ]
    if not available:
        paragraphs += ["## Resultados y discusión",
                       "**Experimentos todavía en ejecución.** El informe se completa con `python run.py report` después de terminar los 22 experimentos y ejecutar `evaluate`."]
    else:
        oov = read_json(output / "word2vec_oov.json")
        frozen_truncation = read_json(output / "contextual_truncation.json")
        tuned_truncation = read_json(output / "finetune_truncation.json")
        coverage = [
            {"Partición": name,
             "Tokens fuera de vocabulario (Word2Vec)": f"{100 * oov[split]['token_oov_fraction']:.2f} %",
             "Resúmenes sin tokens utilizables (Word2Vec)": oov[split]["empty_document_count"],
             "Resúmenes truncados (BERT congelado)": f"{100 * frozen_truncation[split]['truncated_fraction']:.2f} %",
             "Resúmenes truncados (BERT ajustado)": f"{100 * tuned_truncation[split]['truncated_fraction']:.2f} %"}
            for split, name in [("train", "Entrenamiento"), ("validation", "Validación"), ("test", "Test")]
        ]
        paragraphs += [
            "### Cobertura de vocabulario y longitud de entrada",
            md_table(coverage, list(coverage[0])),
            "Los porcentajes de Word2Vec se calculan sobre los tokens que quedan tras el preprocesamiento. "
            "El truncamiento de BERT se mide sobre los resúmenes de cada partición.",
            "## Resultados y discusión",
        ]
        by_name = results.set_index("name")
        plan = read_json(output / "evaluation_plan.json")
        errors = read_json(output / "error_analysis.json")
        data = load_data(cfg)
        test = data.loc[data.split.eq("test")].reset_index(drop=True)
        taxonomy = read_json(cfg["processed_dir"] / "taxonomy.json")
        paragraphs += ["Los 22 experimentos (incluidos ambos niveles y la extensión) se han ejecutado con todo el conjunto preparado. Las configuraciones están fijadas por validación; las tablas siguientes muestran la evaluación de test. La ejecución utiliza CPU y el BERT compacto descrito arriba."]
        candidate_rows = []
        candidate_dir = cfg["artifacts_dir"] / "runs"
        for name in expected_runs():
            folder = candidate_dir / name
            manifest = read_json(folder / "manifest.json")
            search = folder / "validation_search.csv"
            curve = folder / "learning_curves.csv"
            if search.exists() or curve.exists():
                candidates = pd.read_csv(search if search.exists() else curve).to_dict("records")
                for candidate in candidates:
                    selected = abs(candidate["macro_f1"] - manifest["validation"]["macro_f1"]) < 1e-12
                    selected = selected and all(
                        pd.isna(candidate[key]) if value is None else candidate[key] == value
                        for key, value in manifest["selected_params"].items()
                    )
                    candidate_rows.append({"experimento": name, "seleccionado": selected, **candidate})
        pd.DataFrame(candidate_rows).to_csv(output / "validation_candidates.csv", index=False)
        paragraphs += ["La [tabla de candidatos](results/validation_candidates.csv) reúne las búsquedas de SVM y extensión y las épocas de MLP y BERT. En nivel 1, SVM conserva C y pesos de nivel 2, MLP conserva dropout y BERT conserva la tasa de aprendizaje. MLP y BERT vuelven a elegir la época en validación con las nuevas etiquetas."]
        for level in [2, 1]:
            rows = results[results.level.eq(level)].sort_values("validation_macro_f1", ascending=False)
            table = [{"Modelo": r["name"], "F1 validación": f"{r['validation_macro_f1']:.4f}",
                      "Accuracy test": f"{r['accuracy']:.4f}", "Macro-F1 test": f"{r['macro_f1']:.4f}",
                      "F1 ponderado test": f"{r['weighted_f1']:.4f}",
                      "IC 95 % macro-F1": f"[{r['macro_f1_ci95_low']:.4f}, {r['macro_f1_ci95_high']:.4f}]"}
                     for r in rows.to_dict("records")]
            paragraphs += [f"### Nivel {level}", md_table(table, list(table[0])),
                           f"![Comparación nivel {level}](results/figures/comparison_l{level}.png)"]
            if level == 2:
                bert = pd.read_csv(output / "per_class/l2_finetune.csv").set_index("category")
                rare_classes = pd.read_csv(output / "class_distribution.csv").nsmallest(10, "train")["category"]
                no_hits = int(bert.loc[rare_classes, "recall"].eq(0).sum())
                zero_f1 = int(bert["f1-score"].eq(0).sum())
                paragraphs += [
                    f"El BERT ajustado obtiene un {100 * by_name.at['l2_finetune', 'accuracy']:.2f} % de aciertos "
                    f"y un macro-F1 de {by_name.at['l2_finetune', 'macro_f1']:.4f}. En la tabla se ve cómo la exactitud "
                    "y el macro-F1 ordenan de forma distinta las tres configuraciones con BERT. En BERT ajustado, "
                    f"{zero_f1} de {len(bert)} tienen F1 igual a cero. Entre las {len(rare_classes)} categorías con "
                    f"menos proyectos de entrenamiento, {no_hits} quedaron sin ningún acierto. Esas categorías tienen "
                    "el mismo peso en el macro-F1 que las más frecuentes. "
                    "[Desglose de BERT ajustado](results/per_class/l2_finetune.csv).",
                    "El entrenamiento con entropía cruzada sin ponderar da el mismo peso a cada ejemplo, por lo que "
                    "las categorías frecuentes aportan más ejemplos a la pérdida. Eso puede influir en el patrón observado. "
                    "El límite de tokens y el presupuesto de épocas también condicionan el resultado. Para medir el efecto "
                    "de cada decisión por separado haría falta variar una a la vez con los demás ajustes fijos.",
                ]
            best = plan["selection"][str(level)]
            e = errors[best]
            alt = e["fraction_errors_in_discarded_labels"]
            paragraphs += [f"La configuración elegida por validación es **{best}**. Comete {e['n_errors']} errores; en el {100*alt:.2f} % de ellos la predicción pertenece a otra etiqueta real descartada al simplificar a etiqueta única. Ese desacuerdo mide también ambigüedad del objetivo, no solo incapacidad de reconocer el tema. [Análisis de errores](results/error_analysis.json).",
                           f"![Confusión nivel {level}](results/figures/confusion_l{level}.png)",
                           f"[Desglose por clase del modelo seleccionado](results/per_class/{best}.csv)."]
            if level == 2:
                paragraphs += [f"El {100*e['fraction_errors_same_parent']:.2f} % de los errores enfrenta categorías de nivel 2 con la misma raíz. El resto cruza ramas de primer nivel."]
                by_class = pd.read_csv(output / "per_class" / f"{best}.csv")
                examples = pd.concat([by_class.nlargest(2, "support"), by_class.nsmallest(2, "support")]).drop_duplicates()
                categories = [{"Categoría": row["category"], "Casos en test": int(row["support"]),
                               "Precisión": f"{row['precision']:.3f}", "Recall": f"{row['recall']:.3f}",
                               "F1": f"{row['f1-score']:.3f}"} for row in examples.to_dict("records")]
                paragraphs += ["Las dos categorías más frecuentes en test y las dos con menos ejemplos ilustran "
                               "por qué el soporte importa al interpretar F1 por clase. En una categoría rara, "
                               "una sola predicción puede cambiar mucho el resultado.",
                               md_table(categories, ["Categoría", "Casos en test", "Precisión", "Recall", "F1"])]
            predictions = pd.read_csv(cfg["artifacts_dir"] / "runs" / best / "test_predictions.csv", dtype=str)
            pairs_frame = pd.DataFrame({"real": test[f"label_l{level}"].astype(str), "predicted": predictions.prediction})
            pairs_frame = pairs_frame[pairs_frame.real.ne(pairs_frame.predicted)]
            frequent = pairs_frame.groupby(["real", "predicted"]).size().sort_values(ascending=False).head(8).reset_index(name="errors")
            frequent["real_category"] = frequent.real.map(taxonomy["names"])
            frequent["predicted_category"] = frequent.predicted.map(taxonomy["names"])
            frequent.to_csv(output / f"frequent_confusions_l{level}.csv", index=False)
            confusion_rows = [{"Clase real": r.real_category, "Predicción": r.predicted_category, "Errores": r.errors}
                              for r in frequent.itertuples()]
            paragraphs += ["Confusiones más frecuentes (conteos, por tanto influidos por el tamaño de las clases):",
                           md_table(confusion_rows, ["Clase real", "Predicción", "Errores"])]
        paragraphs += ["### Incertidumbre y granularidad",
            f"Intervalos percentiles bootstrap al 95 % con {cfg['bootstrap_resamples']} remuestreos por grupo de texto. Las diferencias se comparan con remuestreo **pareado**: se usa la misma muestra para cada par. No existe un umbral universal de puntos de F1: para cada par se informa el intervalo de su diferencia. Solo hay evidencia de diferencia con este criterio cuando el intervalo excluye cero. Los intervalos condicionan el análisis al entrenamiento fijo y no corrigen las múltiples comparaciones exploratorias.",
            "Cada remuestra mantiene el conjunto fijo de clases. Una clase muy escasa puede quedar ausente al remuestrear, de modo que conviene leer los intervalos junto al soporte. Por ejemplo, `other medical sciences` cuenta con un solo caso en test en el conjunto suministrado. Véase el desglose por clase.",
            "[Todas las diferencias pareadas](results/paired_comparisons.csv) y [métricas completas](results/metrics.csv)."]
        pairs = pd.read_csv(output / "paired_comparisons.csv")
        for level in [2, 1]:
            selected = plan["selection"][str(level)]
            comparisons = pairs[pairs.level.eq(level) & (pairs.a.eq(selected) | pairs.b.eq(selected))]
            inconclusive = comparisons[~comparisons.excludes_zero.astype(bool)]
            if len(inconclusive):
                partners = [r.b if r.a == selected else r.a for r in inconclusive.itertuples()]
                paragraphs += [f"Nivel {level}: el intervalo incluye cero al comparar el modelo seleccionado con **{', '.join(partners)}**. No se afirma una mejora demostrada frente a esas configuraciones. Las otras {len(comparisons)-len(inconclusive)} diferencias excluyen cero según el criterio pareado, con las limitaciones anteriores."]
            else:
                paragraphs += [f"Nivel {level}: las {len(comparisons)} comparaciones del modelo seleccionado tienen intervalos de diferencia que excluyen cero. Existe evidencia de diferencia con el criterio pareado, condicionada al entrenamiento y sin corregir multiplicidad."]
        for kind in ["classical", "mlp"]:
            ranking = []
            for level in [2, 1]:
                r = results[results.level.eq(level) & results.kind.eq(kind)].sort_values("macro_f1", ascending=False)
                ranking.append(" > ".join(r.representation))
            family = "SVM" if kind == "classical" else "MLP"
            paragraphs += [f"Orden por macro-F1 con {family}. En nivel 2, **{ranking[0]}**. En nivel 1, **{ranking[1]}**. Los intervalos de las diferencias indican qué posiciones pueden distinguirse con este test."]

        comparison_rows = []
        for level in [2, 1]:
            for model_a, model_b, description in [
                ("svm_tfidf", "svm_word2vec", "SVM: TF-IDF − Word2Vec"),
                ("mlp_word2vec", "mlp_tfidf", "MLP: Word2Vec − TF-IDF"),
                ("svm_tfidf", "finetune", "SVM con TF-IDF − BERT ajustado"),
            ]:
                a, b = f"l{level}_{model_a}", f"l{level}_{model_b}"
                pair = pairs[((pairs.a == a) & (pairs.b == b)) | ((pairs.a == b) & (pairs.b == a))].iloc[0]
                delta, low, high = pair.delta_macro_f1_a_minus_b, pair.ci95_low, pair.ci95_high
                if pair.a != a:
                    delta, low, high = -delta, -high, -low
                comparison_rows.append({"Nivel": level, "Comparación": description,
                                        "Δ macro-F1": f"{delta:+.4f}", "IC 95 %": f"[{low:.4f}, {high:.4f}]"})
        paragraphs += [md_table(comparison_rows, ["Nivel", "Comparación", "Δ macro-F1", "IC 95 %"]),
                       "Con la MLP, el orden observado de Word2Vec y TF-IDF se mantiene en ambos niveles. En el nivel 1, su diferencia queda dentro de la incertidumbre. También en ese nivel, el intervalo de SVM con TF-IDF frente a BERT ajustado incluye cero."]
        paragraphs += [
            "La MLP con TF-IDF recibe una proyección a 128 componentes ajustada sin etiquetas. Al comprimir el texto "
            "pueden perder peso términos útiles para distinguir algunos temas. La SVM lineal aprovecha directamente "
            "los n-gramas de la matriz dispersa. Para atribuir una parte de la diferencia con Word2Vec a la reducción "
            "haría falta medir la misma MLP con TF-IDF a distintas dimensiones.",
        ]
        pair = pairs[(pairs.a.eq("l1_svm_tfidf") & pairs.b.eq("l1_finetune")) |
                     (pairs.a.eq("l1_finetune") & pairs.b.eq("l1_svm_tfidf"))].iloc[0]
        margin = (pair.delta_macro_f1_a_minus_b - pair.ci95_low if pair.a == "l1_svm_tfidf"
                  else pair.ci95_high - pair.delta_macro_f1_a_minus_b)
        paragraphs += [f"En esa comparación de nivel 1, el extremo inferior queda {margin:.4f} por debajo de la diferencia "
                       f"observada. Con el mismo margen de incertidumbre, haría falta una ventaja de más de {margin:.4f} "
                       "para que todo el intervalo favoreciera a SVM con TF-IDF. La magnitud relevante depende de cada par."]
        paragraphs += ["![Curvas de entrenamiento y validación](results/figures/learning_curves.png)"]
    paragraphs += [
        "## Extensión: qué aporta el texto",
        "Se comparan tres regresiones logísticas con las mismas particiones y búsqueda de C. Una usa solo TF-IDF, otra solo metadatos y la tercera combina ambas entradas. Los metadatos son log(1+coste), log(1+contribución UE), duración en días, número de países distintos y país coordinador. Para contar países se leen los códigos de `countryContr`, se separan los códigos unidos por punto y coma y se eliminan repeticiones. La mediana, los indicadores de ausencia, StandardScaler y la codificación one-hot se ajustan solo con entrenamiento. Se excluyen `topic`, `topic_title`, códigos temáticos, publicaciones y patentes. La ponderación de los metadatos en la combinación se elige entre {0.3, 1, 3} por validación.",
    ]
    if available:
        ext = results[results.kind.eq("extension")].sort_values("level", ascending=False, kind="stable")
        table = [{"Nivel": r["level"], "Entrada": r["representation"],
                  "Accuracy": f"{r['accuracy']:.4f}", "Macro-F1": f"{r['macro_f1']:.4f}"}
                 for r in ext.to_dict("records")]
        paragraphs += [md_table(table, list(table[0]))]
        paragraphs += [
            "En nivel 2, la regresión logística con ambas entradas alcanza un "
            f"{100 * by_name.at['l2_extension_combined', 'accuracy']:.2f} % de aciertos y "
            f"{by_name.at['l2_extension_combined', 'macro_f1']:.4f} de macro-F1. En SVM con TF-IDF esas cifras son "
            f"{100 * by_name.at['l2_svm_tfidf', 'accuracy']:.2f} % y {by_name.at['l2_svm_tfidf', 'macro_f1']:.4f}. "
            "La comparación entre ambos cambia el algoritmo y la ponderación de las clases, entre otros ajustes. "
            "Dentro de la extensión, los tres experimentos usan regresión logística sin ponderar las clases y las mismas "
            "particiones, de modo que podemos comparar lo que aporta cada entrada bajo ese protocolo.",
        ]
        for level in [2, 1]:
            pair = pairs[pairs.a.eq(f"l{level}_extension_combined") & pairs.b.eq(f"l{level}_extension_text")].iloc[0]
            finding = ("El intervalo excluye cero y respalda una diferencia con este protocolo."
                       if pair.excludes_zero else "El intervalo incluye cero y el efecto sigue siendo incierto.")
            paragraphs += [
                f"En nivel {level}, añadir metadatos cambia el macro-F1 en {pair.delta_macro_f1_a_minus_b:+.4f} "
                f"(IC pareado del 95 % [{pair.ci95_low:.4f}, {pair.ci95_high:.4f}]). {finding}"
            ]
    paragraphs += [
        "## Limitaciones y conclusiones",
    ]
    if available:
        selected_scores = results.set_index("name")["macro_f1"]
        paragraphs += [
            f"En el problema de 39 categorías, la validación seleccionó **{plan['selection']['2']}**. "
            f"Obtuvo **{selected_scores[plan['selection']['2']]:.4f}** de macro-F1 en test. "
            f"Para seis categorías, **{plan['selection']['1']}** alcanzó **{selected_scores[plan['selection']['1']]:.4f}**. "
            "Con las variables y el clasificador de la extensión, los resúmenes proporcionan la mayor parte del rendimiento observado."
        ]
    paragraphs += [
        "Las etiquetas son parcialmente automáticas y revisadas por expertos; parte de la correspondencia con el texto puede proceder del propio proceso de anotación. La selección de una sola etiqueta introduce ambigüedad. Las clases pequeñas tienen estimaciones inestables. El bootstrap mide incertidumbre del test, no variación entre semillas de entrenamiento. Se agrupan duplicados exactos normalizados, pero no se ha auditado la similitud semántica entre proyectos diferentes. Los metadatos se estudian como asociación predictiva y no como causas de la temática.",
        "La MLP con TF-IDF usa reducción dimensional y el fine-tuning de BERT-Tiny retiene menos tokens que el extractor congelado. Las diferencias se interpretan para estas configuraciones. Para medir qué aporta el ajuste por sí solo, habría que comparar ambos BERT con el mismo límite de tokens.",
        "## Reproducción y entrega",
        "Los Excel se leen desde `data/raw/`. La [guía de ejecución](docs/USO.md) indica cómo preparar el entorno y reproducir los 22 experimentos. "
        "El archivo `requirements-lock.txt` recoge las versiones que usamos.",
        "## Fuentes y herramientas",
        "Usamos el enunciado `Proyecto_Final_CORDIS_ES_v2.pdf` y los Excel del ZIP H2020 facilitados en la asignatura. "
        "Contamos con el apoyo de Codex para estructurar el proyecto, programar, preparar la documentación y revisar resultados. "
        "Las tablas y gráficas proceden de las ejecuciones del proyecto. "
        "Recogemos las referencias de modelos, bibliotecas y material de apoyo en [FUENTES](docs/FUENTES.md).",
    ]
    rendered = "\n\n".join(paragraphs) + "\n"
    report_path = ROOT / "README.md"
    if output != ROOT / "results":
        report_path = output / "INFORME.md"

        def rebase_link(match):
            target = match[1]
            if target.startswith(("http://", "https://", "#")):
                return match[0]
            path = output / target.removeprefix("results/") if target.startswith("results/") else ROOT / target
            try:
                relative = Path(os.path.relpath(path, report_path.parent)).as_posix()
            except ValueError:  # En Windows, no existe ruta relativa entre discos.
                relative = path.as_posix()
            return f"]({relative})"

        rendered = re.sub(r"\]\(([^)]+)\)", rebase_link, rendered)
    report_path.write_text(rendered, encoding="utf-8")
    print(f"Informe guardado en {report_path}", flush=True)
