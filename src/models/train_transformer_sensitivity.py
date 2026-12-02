"""
Hyperparameter sensitivity check for the fine-tuned transformers.

Question: are the transformer results limited by the (untuned, Hugging Face default)
training configuration? The original runs used learning rate 5e-5, no warm-up, no weight
decay, batch size 16, at most 6 epochs. This script re-trains with named alternative
configurations (see CONFIGS) and the same splits, weighted loss, max length 32, early
stopping (patience 2) on validation macro F1, and seeds set before the model is created,
exactly as in train_transformer_seeds.py. Only predictions are kept.

Run on a Colab GPU:
    !pip install transformers accelerate -q
    %run src/models/train_transformer_sensitivity.py --model distilbert \
        --configs lr2e5_wu_wd lr3e5_wu_wd lr5e5_wu_wd lr1e4_wu_wd --seeds 1 2 \
        --out-dir /content/drive/MyDrive/transaction_categoriser_sens

Output (in --out-dir): <model>_<config>_seed<k>_{test,ood}[_logits].npy and
sensitivity_results_<model>.csv (config, seed, lr, warmup, weight decay, best epoch,
val / test / OOD macro F1). Resumable; one small zip per run is created/downloaded.
Unzip into reports/robustness/sensitivity/ and compare with the five seed runs of the
default configuration (OOD F1 0.882-0.933, mean 0.9072). Note that the configuration
cannot be chosen by validation F1 alone: the validation set is in-distribution and
saturated (about 0.996), so differences must be judged on the OOD set and reported as
a sensitivity analysis, not as tuning on the test data.
"""

import argparse
import gc
import os
import shutil
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import softmax
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)

# name -> (learning rate, warm-up ratio, weight decay); the default is lr 5e-5, 0, 0
CONFIGS = {
    "lr2e5_wu_wd": (2e-5, 0.1, 0.01),
    "lr3e5_wu_wd": (3e-5, 0.1, 0.01),
    "lr5e5_wu_wd": (5e-5, 0.1, 0.01),   # isolates warm-up + weight decay
    "lr1e4_wu_wd": (1e-4, 0.1, 0.01),
}

MODELS = {
    "distilbert": "distilbert-base-uncased",
    "minilm": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
}


def load_split(data_dir: Path, name: str):
    df = pd.read_csv(data_dir / f"{name}.csv")
    return df["transaction_description"].tolist(), df["final_category"].tolist()


class TransactionDataset(Dataset):
    def __init__(self, tokenizer, texts, labels, max_length):
        self.encodings = tokenizer(texts, truncation=True, padding="max_length",
                                   max_length=max_length)
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {"accuracy": accuracy_score(labels, preds),
            "macro_f1": f1_score(labels, preds, average="macro")}


def zip_and_download(paths, zip_name: str, download: bool):
    """Zip the given files (flat, plain file names) and, inside Colab, start a
    browser download. Outside Colab the zip is only created."""
    paths = [p for p in paths if p.exists()]
    with zipfile.ZipFile(zip_name, "w", zipfile.ZIP_DEFLATED) as z:
        for p in paths:
            z.write(p, arcname=p.name)
    print(f"Created {zip_name} ({os.path.getsize(zip_name) / 1e6:.1f} MB, {len(paths)} files)",
          flush=True)
    if not download:
        return
    try:
        from google.colab import files  # pylint: disable=import-error,import-outside-toplevel
        # works only when run with %run, not with !python
        files.download(zip_name)
        print("Download started - check your browser's downloads "
              "(allow multiple downloads if the browser asks).", flush=True)
    except Exception as e:  # ImportError outside Colab; AttributeError under !python
        print(f"(Automatic download not possible here: {type(e).__name__}.) "
              f"The zip is at {os.path.abspath(zip_name)} - download it from the Files "
              "panel or with files.download() in a notebook cell.", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-download", action="store_true",
                    help="do not trigger the Colab browser download")
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--configs", nargs="+",
                    required=True, choices=list(CONFIGS))
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--out-dir", default="reports/robustness/sensitivity")
    ap.add_argument("--model-name", default=None,
                    help="override the Hugging Face model id (testing only)")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-length", type=int, default=32)
    ap.add_argument("--subset", type=int, default=None,
                    help="smoke test: use only the first N training rows")
    args = ap.parse_args()

    data_dir, out_dir = Path(args.data_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_name = args.model_name or MODELS[args.model]
    results_path = out_dir / f"sensitivity_results_{args.model}.csv"

    X_train, y_train = load_split(data_dir, "train")
    X_val, y_val = load_split(data_dir, "val")
    X_test, y_test = load_split(data_dir, "test_in_distribution")
    X_ood, y_ood = load_split(data_dir, "test_ood")
    if args.subset:
        X_train, y_train = X_train[:args.subset], y_train[:args.subset]

    # Same label encoding as the original scripts (alphabetical, fit on all splits).
    enc = LabelEncoder().fit(y_train + y_val + y_test + y_ood)
    num_labels = len(enc.classes_)
    y_train_e, y_val_e = enc.transform(y_train), enc.transform(y_val)
    y_test_e, y_ood_e = enc.transform(y_test), enc.transform(y_ood)
    cw = compute_class_weight(
        "balanced", classes=np.arange(num_labels), y=y_train_e)
    class_weights = torch.tensor(cw, dtype=torch.float)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    def mk(X, y): return TransactionDataset(tokenizer, X, y, args.max_length)  # noqa: E731
    train_ds, val_ds = mk(X_train, y_train_e), mk(X_val, y_val_e)
    test_ds, ood_ds = mk(X_test, y_test_e), mk(X_ood, y_ood_e)

    class WeightedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            loss = torch.nn.CrossEntropyLoss(
                weight=class_weights.to(outputs.logits.device))(outputs.logits, labels)
            return (loss, outputs) if return_outputs else loss

    print(f"Device: {'cuda' if torch.cuda.is_available() else 'CPU (slow!)'} | "
          f"model {model_name} | train {len(train_ds)} | OOD {len(ood_ds)} | "
          f"configs {args.configs} | seeds {args.seeds}", flush=True)

    rows = (pd.read_csv(results_path).to_dict("records")
            if results_path.exists() else [])

    for cfg in args.configs:
        lr, warmup, wd = CONFIGS[cfg]
        for seed in args.seeds:
            tag = f"{args.model}_{cfg}_seed{seed}"
            needed = [out_dir / f"{tag}_{s}{x}.npy" for s in ("test", "ood")
                      for x in ("", "_logits")]
            if all(p.exists() for p in needed):
                print(f"\n== seed {seed}: already done, skipping", flush=True)
                continue

            print(
                f"\n{'=' * 60}\n== {args.model} {cfg} seed {seed}\n{'=' * 60}", flush=True)
            # BEFORE model creation: seeds the new classification head
            set_seed(seed)
            model = AutoModelForSequenceClassification.from_pretrained(
                model_name, num_labels=num_labels)

            ckpt_dir = Path("tmp_checkpoints") / tag
            # warm-up as a number of steps (warmup_ratio was removed in new transformers versions)
            warmup_steps = int(
                round(warmup * np.ceil(len(train_ds) / args.batch_size) * args.epochs))
            targs = TrainingArguments(
                output_dir=str(ckpt_dir),
                num_train_epochs=args.epochs,
                per_device_train_batch_size=args.batch_size,
                per_device_eval_batch_size=args.batch_size * 2,
                eval_strategy="epoch",
                save_strategy="epoch",
                load_best_model_at_end=True,
                metric_for_best_model="macro_f1",
                greater_is_better=True,
                logging_steps=200,
                save_total_limit=2,
                seed=seed,
                learning_rate=lr, warmup_steps=warmup_steps, weight_decay=wd,
                report_to="none",
            )
            trainer = WeightedTrainer(
                model=model, args=targs, train_dataset=train_ds, eval_dataset=val_ds,
                compute_metrics=compute_metrics,
                callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
            )

            start = time.time()
            trainer.train()
            minutes = (time.time() - start) / 60

            best_epoch = None
            for h in trainer.state.log_history:
                if "eval_macro_f1" in h and abs(h["eval_macro_f1"] - trainer.state.best_metric) < 1e-12:
                    best_epoch = h.get("epoch")
            row = {"model": args.model, "config": cfg, "lr": lr, "warmup": warmup,
                   "weight_decay": wd, "seed": seed, "train_minutes": round(minutes, 1),
                   "best_epoch": best_epoch,
                   "epochs_run": round(trainer.state.epoch, 2),
                   "val_macro_f1": round(float(trainer.state.best_metric), 4)}

            for split, ds, y_e in (("test", test_ds, y_test_e), ("ood", ood_ds, y_ood_e)):
                logits = trainer.predict(ds).predictions.astype(np.float32)
                probs = softmax(logits.astype(np.float64),
                                axis=1).astype(np.float32)
                np.save(out_dir / f"{tag}_{split}.npy", probs)
                np.save(out_dir / f"{tag}_{split}_logits.npy", logits)
                pred = probs.argmax(1)
                row[f"{split}_accuracy"] = round(accuracy_score(y_e, pred), 4)
                row[f"{split}_macro_f1"] = round(
                    f1_score(y_e, pred, average="macro"), 4)

            print(f"{cfg} seed {seed}: val {row['val_macro_f1']} | test {row['test_macro_f1']} | "
                  f"OOD macro F1 {row['ood_macro_f1']} | {minutes:.1f} min", flush=True)
            rows = [r for r in rows if not (
                r["seed"] == seed and r["config"] == cfg)] + [row]
            pd.DataFrame(rows).sort_values(
                ["config", "seed"]).to_csv(results_path, index=False)

            # free GPU memory and delete the (large) checkpoints
            del trainer, model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            shutil.rmtree(ckpt_dir, ignore_errors=True)

            # download this seed right away, so a Colab disconnect never loses finished work
            zip_and_download(needed + [results_path],
                             f"{tag}_results.zip", not args.no_download)

    print(f"\nDone. Results: {results_path}")
    if results_path.exists():
        print(pd.read_csv(results_path).to_string(index=False))
    # one combined zip of every seed of this model
    all_files = sorted(out_dir.glob(
        f"{args.model}_*_seed*.npy")) + [results_path]
    zip_and_download(
        all_files, f"{args.model}_sensitivity_all.zip", not args.no_download)


if __name__ == "__main__":
    main()
