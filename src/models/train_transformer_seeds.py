"""
Repeated-seed fine-tuning of DistilBERT / multilingual MiniLM.

Purpose: measure how much the reported OOD macro F1 depends on the random seed
(classification-head initialisation, data order, dropout). Everything else is
identical to train_distilbert_finetuned.py / train_minilm_finetuned.py:
same splits, weighted loss, max length 32, batch size 16, epoch ceiling 6,
early stopping (patience 2) on validation macro F1, best checkpoint restored.

Differences, on purpose:
  * set_seed(seed) is called BEFORE the model is created, so the new
    classification head is initialised from the seed as well. (In the original
    scripts RANDOM_SEED was passed to TrainingArguments, which seeds data order
    and dropout, but the head was created before the Trainer existed.)
  * Only predictions are kept: softmax probabilities AND raw logits for the
    in-distribution test set and the OOD test set, in CSV row order. No model
    weights are saved, so one seed costs ~1 MB of Drive space, not ~250 MB.
  * Resumable: a seed whose files already exist is skipped, so a Colab
    disconnect only loses the seed that was running.

Run on a Colab GPU (same setup as the original training):
    !pip install transformers accelerate -q
    # data/processed/{train,val,test_in_distribution,test_ood}.csv must exist
    !python src/models/train_transformer_seeds.py --model distilbert --seeds 1 2 3 4 \
        --out-dir /content/drive/MyDrive/transaction_categoriser_seeds

Output (in --out-dir):
    <model>_seed<k>_ood.npy        softmax probabilities, float32, (N_ood, 13)
    <model>_seed<k>_test.npy       same for the in-distribution test set
    <model>_seed<k>_ood_logits.npy raw logits (same shape)
    <model>_seed<k>_test_logits.npy
    seed_results_<model>.csv       one row per seed: val/test/OOD macro F1, accuracy,
                                   best epoch, training minutes

Download: after every seed a small zip (<model>_seed<k>_results.zip, ~2 MB) is
downloaded to the browser automatically, and a combined <model>_all_seeds.zip at
the end (use --no-download to switch this off). Unzip into reports/robustness/probs/.

Note: GPU training is not bit-for-bit deterministic even with a fixed seed;
expect tiny run-to-run differences for the same seed.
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
        from google.colab import files
        files.download(zip_name)
        print("Download started - check your browser's downloads "
              "(allow multiple downloads if the browser asks).", flush=True)
    except ImportError:
        print(
            f"(Not running in Colab - zip is at {os.path.abspath(zip_name)})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-download", action="store_true",
                    help="do not trigger the Colab browser download")
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--out-dir", default="reports/robustness/probs")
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
    results_path = out_dir / f"seed_results_{args.model}.csv"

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
          f"seeds {args.seeds}", flush=True)

    rows = (pd.read_csv(results_path).to_dict("records")
            if results_path.exists() else [])

    for seed in args.seeds:
        tag = f"{args.model}_seed{seed}"
        needed = [out_dir / f"{tag}_{s}{x}.npy" for s in ("test", "ood")
                  for x in ("", "_logits")]
        if all(p.exists() for p in needed):
            print(f"\n== seed {seed}: already done, skipping", flush=True)
            continue

        print(f"\n{'=' * 60}\n== {args.model} seed {seed}\n{'=' * 60}", flush=True)
        # BEFORE model creation: seeds the new classification head
        set_seed(seed)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=num_labels)

        ckpt_dir = Path("tmp_checkpoints") / tag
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
        row = {"model": args.model, "seed": seed, "train_minutes": round(minutes, 1),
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

        print(f"seed {seed}: val {row['val_macro_f1']} | test {row['test_macro_f1']} | "
              f"OOD macro F1 {row['ood_macro_f1']} | {minutes:.1f} min", flush=True)
        rows = [r for r in rows if r["seed"] != seed] + [row]
        pd.DataFrame(rows).sort_values(
            "seed").to_csv(results_path, index=False)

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
        f"{args.model}_seed*.npy")) + [results_path]
    zip_and_download(
        all_files, f"{args.model}_all_seeds.zip", not args.no_download)


if __name__ == "__main__":
    main()
