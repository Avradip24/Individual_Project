"""
SmartSpend -- shared helpers for the robustness experiments
(seed stability, selective prediction, temperature scaling, hybrid cascade).

Everything reads the probability files that calibration_all_models.py already
cached in reports/calibration/probs/ (row order = row order of the CSVs), plus
the merchant_cluster column of data/processed/test_ood.csv. No model is loaded
and nothing is retrained here.

Two conventions used by every script:
  * Calibration/selection is never done on the rows that are evaluated.
    Whenever a threshold or temperature is fitted on OOD data, the OOD merchant
    CLUSTERS are split into two disjoint halves (rows of one merchant never end
    up on both sides), and this is repeated with many random splits.
  * log(probability) is used instead of logits. softmax(log p / T) equals
    softmax(z / T), so temperature scaling needs no raw logits.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.preprocessing import LabelEncoder

DATA_DIR = Path("data/processed")
PROB_DIR = Path("reports/calibration/probs")
OUT_DIR = Path("reports/robustness")
LABELS_JSON = Path("models/classical_v2/labels.json")
EPS = 1e-30  # floor before log(); float32 softmax outputs can be ~1e-9, never exactly 0 in practice

SEED_OVERRIDE = {}  # model name -> (file prefix, seed); set by --bert-seed

DISPLAY = {"logistic_regression": "Logistic Regression",
           "distilbert_finetuned": "DistilBERT (fine-tuned)",
           "minilm_finetuned": "MiniLM (fine-tuned)"}
COLORS = {"logistic_regression": "#d9731a", "distilbert_finetuned": "#2a6fbb",
          "minilm_finetuned": "#4d9a5b"}


def load_split(split: str):
    """split: 'ood' or 'test'. Returns (dataframe, y_int, classes, clusters)."""
    fname = {"ood": "test_ood", "test": "test_in_distribution"}[split]
    df = pd.read_csv(DATA_DIR / f"{fname}.csv")
    classes = json.loads(LABELS_JSON.read_text())
    y = LabelEncoder().fit(classes).transform(df["final_category"])
    clusters = df["merchant_cluster"].to_numpy() if "merchant_cluster" in df else None
    return df, y, classes, clusters


def load_probs(model: str, split: str, prob_dir: Path = PROB_DIR) -> np.ndarray:
    if model in SEED_OVERRIDE:  # probabilities of an extra seed from train_transformer_seeds.py
        prefix, seed = SEED_OVERRIDE[model]
        return np.load(OUT_DIR / "probs" / f"{prefix}_seed{seed}_{split}.npy").astype(np.float64)
    return np.load(Path(prob_dir) / f"{model}_{split}.npy").astype(np.float64)


def add_common_args(ap):
    ap.add_argument("--bert-seed", type=int, default=None,
                    help="use the DistilBERT probabilities of this extra seed "
                         "(reports/robustness/probs) instead of the originally reported run")
    ap.add_argument("--out-dir", default=None,
                    help="output folder (default: reports/robustness, or "
                         "reports/robustness/seed_runs/seed<N> with --bert-seed)")


def apply_common_args(args) -> Path:
    """Apply --bert-seed / --out-dir; returns the output folder (created)."""
    if args.bert_seed is not None:
        SEED_OVERRIDE["distilbert_finetuned"] = ("distilbert", args.bert_seed)
    if args.out_dir:
        out = Path(args.out_dir)
    elif args.bert_seed is not None:
        out = OUT_DIR / "seed_runs" / f"seed{args.bert_seed}"
    else:
        out = OUT_DIR
    out.mkdir(parents=True, exist_ok=True)
    return out


def macro_f1(y, pred) -> float:
    return float(f1_score(y, pred, average="macro", zero_division=0))


def log_margin(p: np.ndarray) -> np.ndarray:
    """log p(top1) - log p(top2) = logit margin. Informative even when the
    max probability is saturated at 1.0 (float32 resolution ~6e-8)."""
    lp = np.log(np.clip(p, EPS, 1.0))
    top2 = np.partition(lp, -2, axis=1)[:, -2:]
    return top2[:, 1] - top2[:, 0]


def nll(p: np.ndarray, y: np.ndarray) -> float:
    return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], EPS, 1.0))))


def ece(p: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    """Same definition as calibration_all_models.py: equal-width bins on max prob."""
    conf, correct = p.max(1), (p.argmax(1) == y).astype(float)
    ids = np.digitize(conf, np.linspace(0, 1, n_bins + 1)[1:-1])
    total = 0.0
    for b in range(n_bins):
        m = ids == b
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def apply_temperature(p: np.ndarray, T: float) -> np.ndarray:
    z = np.log(np.clip(p, EPS, 1.0)) / T
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def cluster_halves(clusters: np.ndarray, rng: np.random.Generator):
    """Random cluster-disjoint split into a 'calibration' and an 'evaluation'
    half with roughly equal numbers of ROWS (not clusters). Returns two boolean
    row masks."""
    uniq, counts = np.unique(clusters, return_counts=True)
    order = rng.permutation(len(uniq))
    cum = np.cumsum(counts[order])
    calib_clusters = uniq[order][cum <= counts.sum() / 2]
    calib = np.isin(clusters, calib_clusters)
    return calib, ~calib


def cluster_index(clusters: np.ndarray):
    """cluster id -> array of row indices (for cluster bootstrap)."""
    order = np.argsort(clusters, kind="stable")
    uniq, start = np.unique(clusters[order], return_index=True)
    return [order[a:b] for a, b in zip(start, list(start[1:]) + [len(order)])]


def mean_sd(values) -> str:
    v = np.asarray(values, dtype=float)
    return f"{v.mean():.4f} ± {v.std(ddof=1) if len(v) > 1 else 0:.4f}"
