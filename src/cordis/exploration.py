"""PARTE 1: figuras exploratorias y ejemplos de entrenamiento."""
import textwrap
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from wordcloud import WordCloud

from .common import load_data, read_json, write_json


def savefig(path):
    plt.tight_layout()
    plt.savefig(path, dpi=160, bbox_inches="tight")
    plt.close()


def explore(cfg):
    df = load_data(cfg)
    names = read_json(cfg["processed_dir"] / "taxonomy.json")["names"]
    output = cfg["results_dir"]
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    counts = df.label_l2.value_counts().sort_values()
    plt.figure(figsize=(11, 15))
    plt.barh([textwrap.fill(names[c], 48) for c in counts.index], counts.values, color="#356e9e")
    plt.xlabel("Proyectos")
    plt.title("Distribución de las 39 categorías de segundo nivel")
    plt.yticks(fontsize=8)
    savefig(figures / "classes_l2.png")
    plt.figure(figsize=(8, 4))
    plt.hist(df.word_count, bins=60, color="#356e9e")
    plt.xlabel("Palabras por resumen (separación por espacios)")
    plt.ylabel("Proyectos")
    plt.title("Longitud de los resúmenes")
    savefig(figures / "summary_length.png")
    plt.figure(figsize=(8, 4))
    years = pd.to_datetime(df.startDate, errors="coerce").dt.year.value_counts().sort_index()
    plt.bar(years.index.astype(int).astype(str), years.values, color="#356e9e")
    plt.xticks(rotation=45)
    plt.xlabel("Año de inicio")
    plt.ylabel("Proyectos")
    savefig(figures / "projects_year.png")
    plt.figure(figsize=(8, 4))
    countries = df.coordinatorCountry.value_counts().head(15)
    plt.bar(countries.index, countries.values, color="#356e9e")
    plt.xlabel("País coordinador (15 más frecuentes)")
    plt.ylabel("Proyectos")
    savefig(figures / "projects_country.png")
    # El análisis léxico usa entrenamiento para no inspeccionar el texto del test.
    import re
    counter = Counter(w for text in df.loc[df.split.eq("train"), "summary"]
                      for w in re.findall(r"[a-z]+", text.lower()) if len(w) > 2 and w not in ENGLISH_STOP_WORDS)
    pd.DataFrame(counter.most_common(50), columns=["term", "count"]).to_csv(output / "frequent_terms.csv", index=False)
    cloud = WordCloud(width=1200, height=600, background_color="white", random_state=cfg["seed"],
                      collocations=False).generate_from_frequencies(counter)
    cloud.to_file(str(figures / "wordcloud.png"))
    examples = df[df.split.eq("train")].groupby("label_l2", sort=True).head(1).copy()
    examples["category"] = examples.label_l2.map(names)
    examples["summary_excerpt"] = examples.summary.str[:260]
    examples[["label_l2", "category", "projectID", "title", "summary_excerpt"]].to_csv(
        output / "training_examples.csv", index=False)
    write_json(output / "eda_summary.json", {
        "word_count": df.word_count.describe(percentiles=[0.1, 0.5, 0.9, 0.95, 0.99]).to_dict(),
        "majority_class_l2": names[df.label_l2.value_counts().index[0]],
        "majority_fraction_dataset": float(df.label_l2.value_counts(normalize=True).iloc[0]),
        "largest_smallest_class_ratio": float(counts.max() / counts.min()),
        "smallest_class": {"category": names[counts.index[0]], "count": int(counts.iloc[0])},
        "text_exploration_split": "train"})
    print("Análisis exploratorio y figuras guardados", flush=True)
