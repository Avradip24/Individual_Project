"""
SmartSpend -- does the Logistic Regression result depend on the seed? (local, CPU)

LR with lbfgs is deterministic, so a different random_state alone changes
nothing. What the seed DOES change in train_classical_v2.py is the stratified
40% search subset used to pick C. This script repeats that protocol per seed
(same grid, same selection rule: best validation macro F1, ties -> faster fit),
refits on the full training set, and evaluates. Seed 42 must reproduce the
reported OOD macro F1 (0.8811) -- that is the built-in sanity check.

Uses the cached features from train_classical_v2.py (data/features_v2/*.npz).
Run from the project root:
    uv run python src/eval/lr_seed_check.py --seeds 42 1 2 3 4
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, nargs="+", default=[42, 1, 2, 3, 4])
ap.add_argument("--search-fraction", type=float, default=0.4)
ap.add_argument("--out", default="reports/robustness")
args = ap.parse_args()

OUT = Path(args.out)
(OUT / "probs").mkdir(parents=True, exist_ok=True)
FEAT, DATA = Path("data/features_v2"), Path("data/processed")
SPL = {"train": "train", "val": "val",
       "test": "test_in_distribution", "ood": "test_ood"}
X = {k: sparse.load_npz(FEAT / f"{v}.npz") for k, v in SPL.items()}
classes = json.loads(Path("models/classical_v2/labels.json").read_text())
enc = LabelEncoder().fit(classes)
Y = {k: enc.transform(pd.read_csv(DATA / f"{v}.csv")
                      ["final_category"]) for k, v in SPL.items()}
GRID = [0.1, 0.3, 1, 3, 10, 30]
RES = OUT / "seed_results.csv"

for seed in args.seeds:
    idx, _ = train_test_split(np.arange(X["train"].shape[0]), train_size=args.search_fraction,
                              stratify=Y["train"], random_state=seed)
    cand = []
    for C in GRID:
        t0 = time.time()
        m = LogisticRegression(
            C=C, max_iter=1000, class_weight="balanced", random_state=seed)
        m.fit(X["train"][idx], Y["train"][idx])
        cand.append((f1_score(Y["val"], m.predict(X["val"]), average="macro"),
                     time.time() - t0, C))
        print(f"  seed {seed} C={C}: val F1 {cand[-1][0]:.4f}", flush=True)
    best = sorted(cand, key=lambda c: (-round(c[0], 4), c[1]))[0]
    C = best[2]
    m = LogisticRegression(
        C=C, max_iter=1000, class_weight="balanced", random_state=seed)
    m.fit(X["train"], Y["train"])
    row = {"model": "logistic_regression", "seed": seed, "chosen_C": C}
    for s in ("test", "ood"):
        p = m.predict_proba(X[s])
        np.save(OUT / "probs" /
                f"logistic_regression_seed{seed}_{s}.npy", p.astype(np.float32))
        row[f"{s}_accuracy"] = round(accuracy_score(Y[s], p.argmax(1)), 4)
        row[f"{s}_macro_f1"] = round(
            f1_score(Y[s], p.argmax(1), average="macro"), 4)
    print(row, flush=True)
    new = not RES.exists()
    with open(RES, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
