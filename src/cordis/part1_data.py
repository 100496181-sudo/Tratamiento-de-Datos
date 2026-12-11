"""PARTE 1: datos, etiquetas EuroSciVoc y particiones sin textos repetidos cruzados."""
from __future__ import annotations

import ast
import hashlib
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from .common import sha256, write_json


def parse_codes(value):
    """Lee listas almacenadas como texto. Nunca ejecuta el contenido del Excel."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    if isinstance(value, str):
        try:
            value = ast.literal_eval(value)
        except (SyntaxError, ValueError):
            return []
    if not isinstance(value, (list, tuple)):
        return []
    result = []
    for code in value:
        try:
            number = float(code)
            if np.isfinite(number) and number.is_integer():
                result.append(str(int(number)))
        except (ValueError, TypeError):
            continue
    return result


def taxonomy_lookup(taxonomy):
    """Usa rutas completas, no el tamaño del número de código para deducir el nivel."""
    lookup, names, parents = {}, {}, {}
    for row in taxonomy.itertuples(index=False):
        if pd.isna(row.code):
            continue
        code = str(int(float(row.code)))
        codes = [x for x in str(row.full_code).split("/") if x]
        titles = [x for x in str(row.full_path).split("/") if x]
        if not codes or codes[-1] != code or len(codes) != len(titles):
            raise ValueError(f"Ruta taxonómica inconsistente para {code}")
        for i, ancestor in enumerate(codes):
            names[ancestor] = titles[i]
            if i:
                parents[ancestor] = codes[i - 1]
        lookup[code] = {"l1": codes[0], "l2": codes[1] if len(codes) > 1 else None}
    return lookup, names, parents


def label_project(codes, lookup):
    """Primera categoría VÁLIDA de nivel 2; conserva el resto para analizar ambigüedad."""
    valid = [lookup[c] for c in codes if c in lookup and lookup[c]["l2"] is not None]
    if not valid:
        return None
    return {"label_l1": valid[0]["l1"], "label_l2": valid[0]["l2"],
            "all_l1": list(dict.fromkeys(x["l1"] for x in valid)),
            "all_l2": list(dict.fromkeys(x["l2"] for x in valid))}


def text_group(text):
    normalized = " ".join(str(text).lower().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def count_countries(value):
    """Cuenta países distintos, también cuando el campo contiene `ES;ES|importe`."""
    countries = set()
    for entry in str(value).split():
        codes, separator, _ = entry.partition("|")
        if separator:
            countries.update(code for code in codes.split(";") if code)
    return len(countries) if countries else np.nan


def make_splits(df, seed, train_fraction=0.7, validation_fraction=0.15, test_fraction=0.15):
    """Estratifica grupos por su primera etiqueta, con mínimos por clase cuando es posible.

    Las proporciones son aproximadas por redondeo y por mantener grupos indivisibles.
    Cada grupo (resumen idéntico normalizado) recibe una única partición.
    """
    if not np.isclose(train_fraction + validation_fraction + test_fraction, 1):
        raise ValueError("Las proporciones deben sumar uno")
    if min(train_fraction, validation_fraction, test_fraction) <= 0:
        raise ValueError("Las tres proporciones deben ser positivas")
    representatives = df.sort_values("projectID").drop_duplicates("text_group")
    rng = np.random.default_rng(seed)
    assignments, rare = {}, []
    for label, rows in representatives.groupby("label_l2", sort=True):
        groups = rows.text_group.to_numpy().copy()
        rng.shuffle(groups)
        n = len(groups)
        if n >= 3:
            nv = max(1, int(round(n * validation_fraction)))
            nt = max(1, int(round(n * test_fraction)))
            while nv + nt >= n:
                if nv >= nt and nv > 1:
                    nv -= 1
                elif nt > 1:
                    nt -= 1
                else:
                    raise ValueError("No se pueden crear las particiones")
        else:
            nv, nt = (1, 0) if n == 2 else (0, 0)
            rare.append({"label": str(label), "groups": n})
        for i, group in enumerate(groups):
            assignments[group] = "test" if i < nt else "validation" if i < nt + nv else "train"
    split = df.text_group.map(assignments)
    train_labels = set(df.loc[split == "train", "label_l2"])
    if set(df.label_l2) - train_labels:
        raise ValueError("Hay clases sin entrenamiento tras agrupar duplicados")
    return split, rare


def metadata_features(df):
    """Variables de la extensión. No utiliza topic, topic_title ni códigos temáticos."""
    result = pd.DataFrame(index=df.index)
    for source, target in [("totalCost", "log_cost"), ("ecMaxContribution", "log_contribution")]:
        values = pd.to_numeric(df[source], errors="coerce")
        result[target] = np.log1p(values.where(values >= 0))
    start = pd.to_datetime(df.startDate, errors="coerce")
    end = pd.to_datetime(df.endDate, errors="coerce")
    duration = (end - start).dt.total_seconds() / 86400
    result["duration_days"] = duration.where(duration >= 0)
    result["n_countries"] = df.countryContr.map(count_countries)
    result["coordinatorCountry"] = df.coordinatorCountry.fillna("UNKNOWN").astype(str)
    return result


def prepare(cfg):
    raw = cfg["data_dir"]
    projects = pd.read_excel(raw / "projects.xlsx")
    taxonomy = pd.read_excel(raw / "SciVocCodes.xlsx")
    required = {"projectID", "summary", "euroSciVocCode", "startDate", "endDate",
                "totalCost", "ecMaxContribution", "countryContr", "coordinatorCountry"}
    if required - set(projects.columns):
        raise ValueError(f"Faltan columnas: {required - set(projects.columns)}")
    if projects.projectID.duplicated().any():
        raise ValueError("Hay identificadores de proyecto repetidos")
    lookup, names, parents = taxonomy_lookup(taxonomy)
    labels = [label_project(parse_codes(v), lookup) for v in projects.euroSciVocCode]
    valid = np.array([v is not None for v in labels])
    first_only_valid = sum(bool(codes) and codes[0] in lookup and lookup[codes[0]]["l2"] is not None
                           for codes in projects.euroSciVocCode.map(parse_codes))
    df = projects.loc[valid].copy().reset_index(drop=True)
    labels_df = pd.DataFrame([v for v in labels if v is not None])
    df = pd.concat([df, labels_df], axis=1)
    label_valid_n = len(df)
    # El control 90,31 % se calcula ANTES de cualquier limpieza del texto.
    empty = df.summary.fillna("").str.strip().eq("")
    df = df.loc[~empty].copy()
    df["projectID"] = df.projectID.astype(str)
    df["summary"] = df.summary.astype(str)
    df["text_group"] = df.summary.map(text_group)
    df["word_count"] = df.summary.str.split().str.len()
    df["split"], rare = make_splits(df, cfg["seed"], cfg["train_fraction"],
                                    cfg["validation_fraction"], cfg["test_fraction"])
    df = df.sort_values("projectID").reset_index(drop=True)
    for col in ["startDate", "endDate"]:
        df[col] = pd.to_datetime(df[col], errors="coerce").dt.strftime("%Y-%m-%d").where(df[col].notna(), None)
    output = cfg["processed_dir"] / "projects.jsonl"
    df.to_json(output, orient="records", lines=True, force_ascii=False)
    taxonomy_info = {"names": names, "parents": parents,
                     "l1": sorted(df.label_l1.unique()), "l2": sorted(df.label_l2.unique())}
    write_json(cfg["processed_dir"] / "taxonomy.json", taxonomy_info)
    df[["projectID", "text_group", "label_l1", "label_l2", "split"]].to_csv(
        cfg["processed_dir"] / "splits.csv", index=False)
    # Copia pública de la distribución sin texto ni identificadores de proyectos.
    counts = pd.crosstab(df.label_l2, df.split).reindex(columns=["train", "validation", "test"], fill_value=0)
    counts.insert(0, "category", [names[c] for c in counts.index])
    counts.to_csv(cfg["results_dir"] / "class_distribution.csv", index_label="code")
    conflicts = df.groupby("text_group").label_l2.nunique()
    audit = {
        "raw_projects": len(projects), "raw_columns": len(projects.columns),
        "valid_label_projects": label_valid_n,
        "label_retention_percent": 100 * label_valid_n / len(projects),
        "first_code_only_valid_projects": int(first_only_valid),
        "first_code_only_retention_percent": 100 * first_only_valid / len(projects),
        "recovered_by_first_valid_rule": int(label_valid_n - first_only_valid),
        "discarded_no_valid_l2": int((~valid).sum()), "discarded_empty_summary": int(empty.sum()),
        "model_projects": len(df), "n_classes_l1": df.label_l1.nunique(), "n_classes_l2": df.label_l2.nunique(),
        "split_counts": df.split.value_counts().to_dict(),
        "duplicate_text_extra_rows": int(df.text_group.duplicated().sum()),
        "duplicate_text_groups_with_conflicting_labels": int((conflicts > 1).sum()),
        "taxonomy_rows": len(taxonomy), "taxonomy_missing_codes": int(taxonomy.code.isna().sum()),
        "single_l2_fraction": float(df.all_l2.map(len).eq(1).mean()),
        "single_l1_fraction": float(df.all_l1.map(len).eq(1).mean()),
        "rare_class_split_exceptions": rare,
        "missing_values_raw": projects.isna().sum().to_dict(),
        "dtypes_raw": projects.dtypes.astype(str).to_dict(),
        "sha256_raw": {p.name: sha256(p) for p in [raw / "projects.xlsx", raw / "SciVocCodes.xlsx"]},
        "sha256_processed": sha256(output),
        "seed": cfg["seed"],
    }
    write_json(cfg["results_dir"] / "data_audit.json", audit)
    print(f"Datos: {len(projects)} -> {len(df)}, retención de etiquetas {audit['label_retention_percent']:.4f} %", flush=True)
    print(f"Clases: L2={audit['n_classes_l2']}, L1={audit['n_classes_l1']}. {audit['split_counts']}", flush=True)
    return df
