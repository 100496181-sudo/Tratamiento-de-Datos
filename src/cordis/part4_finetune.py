"""PARTE 4: fine-tuning supervisado del encoder completo con Hugging Face."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding

from .common import load_data, provenance, read_json, run_dir, seed_everything, write_json
from .evaluation import metrics
from .representations import pretrained_dir, torch_device


class EncodedDocuments(Dataset):
    def __init__(self, texts, tokenizer, max_length, labels=None):
        self.encoded = tokenizer(list(texts), truncation=True, max_length=max_length, padding=False)
        self.labels = labels

    def __len__(self):
        return len(self.encoded["input_ids"])

    def __getitem__(self, index):
        item = {k: v[index] for k, v in self.encoded.items()}
        if self.labels is not None:
            item["labels"] = int(self.labels[index])
        return item


def predict_transformer(model, loader, device):
    model.eval()
    pred = []
    with torch.inference_mode():
        for batch in loader:
            inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            pred.extend(model(**inputs).logits.argmax(1).cpu().tolist())
    return np.array(pred)


def train_finetune(cfg, level):
    df = load_data(cfg)
    train, val = df.split.eq("train"), df.split.eq("validation")
    labels = sorted(df[f"label_l{level}"].unique())
    label2id = {c: i for i, c in enumerate(labels)}
    y_train = [label2id[c] for c in df.loc[train, f"label_l{level}"]]
    y_val = np.array([label2id[c] for c in df.loc[val, f"label_l{level}"]])
    local, device = pretrained_dir(cfg), torch_device(cfg)
    if not (local / "source.json").exists():
        raise FileNotFoundError("Ejecuta primero download-model")
    tokenizer = AutoTokenizer.from_pretrained(local, local_files_only=True)
    maximum = cfg["finetune"]["max_length"]
    raw_tokens = tokenizer(df.summary.tolist(), truncation=False, padding=False, verbose=False)
    lengths = np.array([len(ids) for ids in raw_tokens["input_ids"]])
    truncation = {split: {"truncated_fraction": float((lengths[df.split.eq(split)] > maximum).mean()),
                          "mean_original_tokens": float(lengths[df.split.eq(split)].mean()),
                          "max_length_used": maximum}
                  for split in ["train", "validation", "test"]}
    write_json(cfg["results_dir"] / "finetune_truncation.json", truncation)
    del raw_tokens
    training = EncodedDocuments(df.loc[train, "summary"], tokenizer, maximum, y_train)
    validation = EncodedDocuments(df.loc[val, "summary"], tokenizer, maximum)
    settings = cfg["finetune"]
    collator = DataCollatorWithPadding(tokenizer=tokenizer, return_tensors="pt")
    val_loader = DataLoader(validation, batch_size=settings["batch_size"] * 2, collate_fn=collator)
    folder = run_dir(cfg, f"l{level}_finetune")
    choices = settings["learning_rate"]
    if level == 1:
        previous = read_json(run_dir(cfg, "l2_finetune") / "manifest.json")
        choices = [previous["selected_params"]["learning_rate"]]
    best_score, history, start = -1.0, [], time.perf_counter()
    for lr in choices:
        seed_everything(cfg["seed"], cfg["torch_threads"])
        model = AutoModelForSequenceClassification.from_pretrained(
            local, num_labels=len(labels), id2label=dict(enumerate(labels)), label2id=label2id,
            local_files_only=True, problem_type="single_label_classification").to(device)
        # A diferencia del extractor congelado, aquí todos los parámetros reciben gradientes.
        for parameter in model.parameters():
            parameter.requires_grad_(True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=settings["weight_decay"])
        loader = DataLoader(training, batch_size=settings["batch_size"], shuffle=True, collate_fn=collator,
                            generator=torch.Generator().manual_seed(cfg["seed"]), num_workers=0)
        local_best, stale = -1.0, 0
        for epoch in range(1, settings["max_epochs"] + 1):
            model.train()
            total_loss = 0.0
            for step, batch in enumerate(loader, 1):
                batch = {k: v.to(device) for k, v in batch.items()}
                optimizer.zero_grad(set_to_none=True)
                loss = model(**batch).loss
                if not torch.isfinite(loss):
                    raise FloatingPointError("Pérdida no finita en fine-tuning")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                total_loss += loss.item() * len(batch["labels"])
                if step % 250 == 0:
                    print(f"Fine-tuning L{level} lr={lr} época={epoch} paso={step}/{len(loader)}", flush=True)
            predictions = predict_transformer(model, val_loader, device)
            score = metrics(y_val, predictions, list(range(len(labels))))
            history.append({"learning_rate": lr, "epoch": epoch, "train_loss": total_loss / len(training), **score})
            pd.DataFrame(history).to_csv(folder / "learning_curves.csv", index=False)
            print(f"Fine-tuning L{level} lr={lr} época={epoch}: F1={score['macro_f1']:.4f}", flush=True)
            if score["macro_f1"] > best_score:
                best_score, best_validation = score["macro_f1"], score
                selected = {"learning_rate": lr, "epoch": epoch}
                model.save_pretrained(folder / "model", safe_serialization=True)
                tokenizer.save_pretrained(folder / "model")
            if score["macro_f1"] > local_best:
                local_best, stale = score["macro_f1"], 0
            else:
                stale += 1
            if stale >= settings["patience"]:
                break
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    write_json(folder / "manifest.json", {**provenance(cfg), "name": folder.name, "kind": "finetune",
               "representation": "finetuned_contextual", "level": level, "labels": labels,
               "selected_params": selected, "validation": best_validation, "selected_on": "validation_macro_f1",
               "source": read_json(local / "source.json"), "max_length": maximum,
               "weights_frozen": False, "truncation": truncation, "training_seconds": time.perf_counter() - start,
               "l1_reuses_l2_learning_rate": level == 1})


def infer_finetune(cfg, folder, manifest, df):
    device = torch_device(cfg)
    model = AutoModelForSequenceClassification.from_pretrained(folder / "model", local_files_only=True).to(device)
    tokenizer = AutoTokenizer.from_pretrained(folder / "model", local_files_only=True)
    texts = df.loc[df.split.eq("test"), "summary"]
    dataset = EncodedDocuments(texts, tokenizer, manifest["max_length"])
    loader = DataLoader(dataset, batch_size=cfg["finetune"]["batch_size"] * 2,
                        collate_fn=DataCollatorWithPadding(tokenizer=tokenizer, return_tensors="pt"))
    return np.array(manifest["labels"])[predict_transformer(model, loader, device)]
