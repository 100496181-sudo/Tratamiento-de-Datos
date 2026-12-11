"""Configuración, trazabilidad y lectura de los datos ya preparados."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def config(path=None):
    cfg_path = Path(path or ROOT / "configs/default.json").resolve()
    cfg = read_json(cfg_path)
    if "extends" in cfg:
        base_path = cfg_path.parent / cfg.pop("extends")
        base = read_json(base_path)
        base.update(cfg)
        cfg = base
    # Las rutas relativas pertenecen al proyecto, no al directorio de lanzamiento.
    for key in ["data_dir", "processed_dir", "artifacts_dir", "results_dir"]:
        p = Path(cfg[key])
        cfg[key] = p if p.is_absolute() else ROOT / p
        cfg[key].mkdir(parents=True, exist_ok=True)
    return cfg


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def seed_everything(seed, torch_threads=4):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    torch.set_num_threads(torch_threads)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def provenance(cfg):
    packages = {}
    for name in ["numpy", "pandas", "scikit-learn", "scipy", "gensim", "torch", "transformers"]:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "packages": packages,
            "seed": cfg["seed"], "config": cfg,
            "dataset_sha256": sha256(cfg["processed_dir"] / "projects.jsonl")}


def load_data(cfg):
    path = cfg["processed_dir"] / "projects.jsonl"
    if not path.exists():
        raise FileNotFoundError("Primero ejecuta: python -m cordis prepare")
    df = pd.read_json(path, lines=True, dtype={"projectID": str, "label_l1": str, "label_l2": str})
    return df.sort_values("projectID").reset_index(drop=True)


def partition(df, name):
    return df.loc[df["split"] == name].copy().reset_index(drop=True)


def run_dir(cfg, name):
    path = cfg["artifacts_dir"] / "runs" / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def check_fingerprint(cfg, manifest):
    if manifest["dataset_sha256"] != sha256(cfg["processed_dir"] / "projects.jsonl"):
        raise ValueError("Los datos/particiones han cambiado. Regenera las representaciones y modelos.")
