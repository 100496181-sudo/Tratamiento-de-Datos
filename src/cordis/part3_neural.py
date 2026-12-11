"""PARTE 3: MLP propia en PyTorch sobre las tres representaciones."""
from __future__ import annotations

import copy
import time

import joblib
import numpy as np
import pandas as pd
import torch
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .common import load_data, provenance, read_json, run_dir, seed_everything, write_json
from .evaluation import metrics
from .representations import load_features, torch_device


class DocumentMLP(nn.Module):
    """Vector documental -> capa oculta ReLU -> dropout -> logits por clase."""

    def __init__(self, input_dim, hidden_dim, n_classes, dropout):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(),
                                    nn.Dropout(dropout), nn.Linear(hidden_dim, n_classes))

    def forward(self, x):
        return self.layers(x)


def neural_inputs(cfg, representation, df, fit=False, folder=None):
    X, info = load_features(cfg, representation, df)
    train = df.split.eq("train").to_numpy()
    if fit:
        reducer = None
        if sparse.issparse(X):
            n_components = min(cfg["neural"]["svd_components"], X.shape[1] - 1, int(train.sum()) - 1)
            reducer = TruncatedSVD(n_components=n_components, n_iter=5, random_state=cfg["seed"])
            reducer.fit(X[train])
            X = reducer.transform(X)
        scaler = StandardScaler().fit(X[train])
        transforms = {"svd": reducer, "scaler": scaler}
        joblib.dump(transforms, folder / "transforms.joblib")
    else:
        transforms = joblib.load(folder / "transforms.joblib")
        if transforms["svd"] is not None:
            X = transforms["svd"].transform(X)
    return transforms["scaler"].transform(X).astype(np.float32), info


def predict_mlp(model, X, device, batch_size=256):
    model.eval()
    outputs = []
    with torch.inference_mode():
        for start in range(0, len(X), batch_size):
            outputs.extend(model(torch.from_numpy(X[start:start + batch_size]).to(device)).argmax(1).cpu().tolist())
    return np.array(outputs)


def train_neural(cfg, representation, level):
    df = load_data(cfg)
    folder = run_dir(cfg, f"l{level}_mlp_{representation}")
    X, info = neural_inputs(cfg, representation, df, fit=True, folder=folder)
    train, val = df.split.eq("train").to_numpy(), df.split.eq("validation").to_numpy()
    labels = sorted(df[f"label_l{level}"].unique())
    mapping = {c: i for i, c in enumerate(labels)}
    y = np.array([mapping[c] for c in df[f"label_l{level}"]])
    settings, device = cfg["neural"], torch_device(cfg)
    counts = np.bincount(y[train], minlength=len(labels))
    weights = np.sqrt(counts.sum() / (len(labels) * np.maximum(counts, 1)))
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
    choices = settings["dropout"]
    if level == 1:
        previous = read_json(run_dir(cfg, f"l2_mlp_{representation}") / "manifest.json")
        choices = [previous["selected_params"]["dropout"]]
    best_global, best_score, rows = None, -1.0, []
    start = time.perf_counter()
    for dropout in choices:
        seed_everything(cfg["seed"], cfg["torch_threads"])
        model = DocumentMLP(X.shape[1], settings["hidden_dim"], len(labels), dropout).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], weight_decay=0.01)
        dataset = TensorDataset(torch.from_numpy(X[train]), torch.from_numpy(y[train]))
        loader = DataLoader(dataset, batch_size=settings["batch_size"], shuffle=True,
                            generator=torch.Generator().manual_seed(cfg["seed"]), num_workers=0)
        local_best, stale = -1.0, 0
        for epoch in range(1, settings["max_epochs"] + 1):
            model.train()
            total_loss = 0.0
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(xb), yb)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Pérdida no finita en la MLP")
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                total_loss += loss.item() * len(xb)
            pred = predict_mlp(model, X[val], device)
            score = metrics(y[val], pred, list(range(len(labels))))
            rows.append({"dropout": dropout, "epoch": epoch, "train_loss": total_loss / train.sum(), **score})
            print(f"MLP L{level} {representation} dropout={dropout} época={epoch}: F1={score['macro_f1']:.4f}", flush=True)
            if score["macro_f1"] > best_score:
                best_score = score["macro_f1"]
                best_global = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                selected = {"dropout": dropout, "epoch": epoch}
                validation = score
            if score["macro_f1"] > local_best:
                local_best, stale = score["macro_f1"], 0
            else:
                stale += 1
            if stale >= settings["patience"]:
                break
    torch.save(best_global, folder / "model.pt")
    pd.DataFrame(rows).to_csv(folder / "learning_curves.csv", index=False)
    write_json(folder / "manifest.json", {**provenance(cfg), "name": folder.name, "kind": "mlp",
               "representation": representation, "level": level, "labels": labels,
               "input_dim": X.shape[1], "hidden_dim": settings["hidden_dim"],
               "selected_params": selected, "validation": validation, "selected_on": "validation_macro_f1",
               "class_weight": "inverse_square_root_frequency_from_train", "training_seconds": time.perf_counter() - start,
               "feature_source": info.get("source"), "l1_reuses_l2_dropout": level == 1})


def infer_neural(cfg, folder, manifest, df):
    device = torch_device(cfg)
    X, _ = neural_inputs(cfg, manifest["representation"], df, folder=folder)
    model = DocumentMLP(manifest["input_dim"], manifest["hidden_dim"], len(manifest["labels"]),
                        manifest["selected_params"]["dropout"]).to(device)
    model.load_state_dict(torch.load(folder / "model.pt", map_location=device, weights_only=True))
    selected = df.split.eq("test").to_numpy()
    codes = np.array(manifest["labels"])
    return codes[predict_mlp(model, X[selected], device)]
