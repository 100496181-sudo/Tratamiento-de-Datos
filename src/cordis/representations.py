"""PARTES 2 y 3: tres representaciones con ajuste exclusivo en entrenamiento."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from .common import check_fingerprint, load_data, provenance, read_json, write_json
from .text import stable_hash, tokens


def feature_path(cfg, representation):
    path = cfg["artifacts_dir"] / "features" / representation
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_features(cfg, name, df, matrix, info):
    path = feature_path(cfg, name)
    if sparse.issparse(matrix):
        sparse.save_npz(path / "matrix.npz", matrix.astype(np.float32))
        storage = "sparse"
    else:
        np.save(path / "matrix.npy", np.asarray(matrix, dtype=np.float32))
        storage = "dense"
    write_json(path / "manifest.json", {**provenance(cfg), "representation": name,
               "storage": storage, "project_ids": df.projectID.tolist(), "shape": list(matrix.shape), **info})


def load_features(cfg, name, df=None):
    path = feature_path(cfg, name)
    manifest = read_json(path / "manifest.json")
    check_fingerprint(cfg, manifest)
    if df is not None and manifest["project_ids"] != df.projectID.tolist():
        raise ValueError("Orden de filas incompatible en las representaciones")
    matrix = sparse.load_npz(path / "matrix.npz") if manifest["storage"] == "sparse" else np.load(path / "matrix.npy")
    return matrix, manifest


def tokenized_corpus(cfg, df):
    path = cfg["artifacts_dir"] / "tokens.json"
    if path.exists():
        cached = read_json(path)
        try:
            check_fingerprint(cfg, cached)
            return cached["tokens"]
        except ValueError:
            pass
    docs = []
    for i, text in enumerate(df.summary):
        docs.append(tokens(text))
        if (i + 1) % 5000 == 0:
            print(f"Preprocesamiento: {i + 1}/{len(df)}", flush=True)
    write_json(path, {**provenance(cfg), "tokens": docs})
    return docs


def build_lexical(cfg, requested=("tfidf", "word2vec")):
    df = load_data(cfg)
    docs = tokenized_corpus(cfg, df)
    train = df.split.eq("train").to_numpy()
    if "tfidf" in requested:
        params = dict(cfg["tfidf"])
        params["ngram_range"] = tuple(params["ngram_range"])
        # Ya son tokens de Snowball unidos por espacios; no se repite el análisis.
        vec = TfidfVectorizer(**params, lowercase=False, tokenizer=str.split, token_pattern=None, dtype=np.float32)
        texts = [" ".join(d) for d in docs]
        vec.fit([texts[i] for i in np.flatnonzero(train)])
        matrix = vec.transform(texts)
        path = feature_path(cfg, "tfidf")
        joblib.dump(vec, path / "vectorizer.joblib")
        save_features(cfg, "tfidf", df, matrix, {"parameters": params, "fit_split": "train"})
        print(f"TF-IDF: {matrix.shape}, {matrix.nnz / np.prod(matrix.shape):.4%} no ceros", flush=True)
    if "word2vec" in requested:
        from gensim.models import Word2Vec
        model = Word2Vec(sentences=[docs[i] for i in np.flatnonzero(train)],
                         seed=cfg["seed"], hashfxn=stable_hash, **cfg["word2vec"])
        matrix = np.zeros((len(df), cfg["word2vec"]["vector_size"]), dtype=np.float32)
        usable, totals = np.zeros(len(df), int), np.array([len(d) for d in docs])
        for i, doc in enumerate(docs):
            words = [w for w in doc if w in model.wv]
            usable[i] = len(words)
            if words:
                matrix[i] = model.wv[words].mean(axis=0)
        oov = {}
        for split in ["train", "validation", "test"]:
            mask = df.split.eq(split).to_numpy()
            oov[split] = {"token_oov_fraction": float(1 - usable[mask].sum() / max(totals[mask].sum(), 1)),
                          "empty_document_count": int((usable[mask] == 0).sum())}
        model.save(str(feature_path(cfg, "word2vec") / "word2vec.model"))
        save_features(cfg, "word2vec", df, matrix, {"parameters": cfg["word2vec"], "fit_split": "train", "oov": oov})
        write_json(cfg["results_dir"] / "word2vec_oov.json", oov)
        print(f"Word2Vec: {matrix.shape}, OOV validación={oov['validation']}", flush=True)


def pretrained_dir(cfg):
    name = cfg["contextual"]["model"].replace("/", "--")
    return cfg["artifacts_dir"] / "pretrained" / name


def download_model(cfg):
    """Descarga explícita y revisión fijada; los experimentos posteriores son locales."""
    import truststore
    truststore.inject_into_ssl()
    from huggingface_hub import HfApi, snapshot_download
    settings = cfg["contextual"]
    target = pretrained_dir(cfg)
    info = HfApi().model_info(settings["model"], revision=settings["revision"])
    revision = info.sha
    files = {s.rfilename for s in info.siblings}
    weight_files = ["model.safetensors"] if "model.safetensors" in files else ["pytorch_model.bin"]
    snapshot_download(settings["model"], revision=revision, local_dir=target,
                      allow_patterns=["config.json", "tokenizer*", "vocab.txt", "special_tokens_map.json",
                                      "merges.txt", "vocab.json", *weight_files])
    write_json(target / "source.json", {"model": settings["model"], "revision": revision})
    print(f"Modelo descargado: {settings['model']} @ {revision}", flush=True)


def torch_device(cfg):
    import torch
    requested = cfg["contextual"]["device"]
    return torch.device("cuda" if torch.cuda.is_available() else "cpu") if requested == "auto" else torch.device(requested)


def build_contextual(cfg):
    import torch
    from transformers import AutoModel, AutoTokenizer

    df = load_data(cfg)
    local = pretrained_dir(cfg)
    if not (local / "source.json").exists():
        raise FileNotFoundError("Descarga primero el modelo: python -m cordis download-model")
    tokenizer = AutoTokenizer.from_pretrained(local, local_files_only=True)
    model = AutoModel.from_pretrained(local, local_files_only=True).to(torch_device(cfg))
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    settings = cfg["contextual"]
    vectors, lengths = [], []
    # Tokenizar sin truncar mide la pérdida de información. El modelo recibe el texto original.
    for start in range(0, len(df), settings["batch_size"]):
        texts = df.summary.iloc[start:start + settings["batch_size"]].tolist()
        raw = tokenizer(texts, truncation=False, verbose=False)
        lengths.extend([len(x) for x in raw["input_ids"]])
        batch = tokenizer(texts, padding=True, truncation=True, max_length=settings["max_length"],
                          return_special_tokens_mask=True, return_tensors="pt")
        special = batch.pop("special_tokens_mask").to(model.device)
        batch = {k: v.to(model.device) for k, v in batch.items()}
        with torch.inference_mode():
            states = model(**batch).last_hidden_state
            # Media de tokens reales: excluye padding y tokens especiales CLS/SEP.
            mask = (batch["attention_mask"] * (1 - special)).unsqueeze(-1)
            vector = (states * mask).sum(1) / mask.sum(1).clamp(min=1)
        vectors.append(vector.cpu().numpy())
        if start % (settings["batch_size"] * 50) == 0:
            print(f"Embeddings congelados: {start}/{len(df)}", flush=True)
    truncation = {}
    lengths = np.array(lengths)
    for split in ["train", "validation", "test"]:
        selected = lengths[df.split.eq(split)]
        truncation[split] = {"truncated_fraction": float((selected > settings["max_length"]).mean()),
                             "mean_tokens": float(selected.mean()), "max_tokens": int(selected.max())}
    save_features(cfg, "contextual", df, np.vstack(vectors), {"parameters": settings,
                  "source": read_json(local / "source.json"), "pooling": "mean_without_special_tokens_or_padding",
                  "long_documents": "truncate_to_first_max_length_tokens", "truncation": truncation,
                  "weights_frozen": True})
    write_json(cfg["results_dir"] / "contextual_truncation.json", truncation)
    print("Embeddings contextuales terminados", flush=True)
