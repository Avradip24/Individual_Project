"""
Selective prediction (risk-coverage) on the OOD test set.

Question: if the system only answers when it is confident and sends the rest to
the user, how low does the error rate get, and how much of the traffic is still
answered? Uses only the cached OOD probabilities; nothing is fitted, so no
calibration split is needed.

Two confidence scores are evaluated for each model:
  msp     maximum predicted probability (the standard choice). DistilBERT's
          probabilities are saturated (almost all above 0.9), so ties are broken
          by the log-margin below.
  margin  log p(top1) - log p(top2), i.e. the logit margin. Not limited by the
          resolution of float32 probabilities near 1.0.

Reported per model and coverage level: error rate among answered rows, accuracy,
macro F1 among answered rows, and the confidence threshold. Also the area under
the risk-coverage curve (AURC, lower is better) and the largest coverage that
keeps the error rate at or below 5 / 2 / 1 percent.

Uncertainty: merchant-cluster bootstrap (whole merchants resampled with
replacement), including the DIFFERENCE between Logistic Regression and
DistilBERT at each coverage level.

Run from the project root:
    uv run python src/eval/selective_prediction.py
    uv run python src/eval/selective_prediction.py --models logistic_regression distilbert_finetuned minilm_finetuned
Outputs (reports/robustness/): selective_prediction.csv, selective_prediction_summary.csv,
selective_prediction_bootstrap.csv, selective_prediction.png
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.eval.robust_common import (  # noqa: E402
    COLORS,
    DISPLAY,
    add_common_args,
    apply_common_args,
    cluster_index,
    load_probs,
    load_split,
    log_margin,
    macro_f1,
)

COVERAGES = [1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.6, 0.5]
RISK_TARGETS = [0.05, 0.02, 0.01]
BOOT_COVERAGES = [0.9, 0.8, 0.7, 0.5]


def ranking(msp, margin, score):
    primary, secondary = (msp, margin) if score == "msp" else (margin, msp)
    return np.lexsort((-secondary, -primary))  # last key = primary, descending


def main():
    global OUT_DIR
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    ap.add_argument("--models", nargs="+",
                    default=["logistic_regression", "distilbert_finetuned"])
    ap.add_argument("--n-boot", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    OUT_DIR = apply_common_args(args)

    _, y, _, clusters = load_split("ood")
    info = {}
    for m in args.models:
        p = load_probs(m, "ood")
        pred = p.argmax(1)
        info[m] = {"pred": pred, "wrong": (pred != y).astype(float),
                   "msp": p.max(1), "margin": log_margin(p)}
    N = len(y)

    # ---- point estimates on the full OOD set ----
    rows, summ = [], []
    curves = {}
    for m, d in info.items():
        for score in ("msp", "margin"):
            order = ranking(d["msp"], d["margin"], score)
            wrong_sorted = d["wrong"][order]
            risk_k = np.cumsum(wrong_sorted) / np.arange(1, N + 1)
            curves[(m, score)] = risk_k
            for cov in COVERAGES:
                k = int(np.ceil(cov * N))
                idx = order[:k]
                rows.append({"model": m, "score": score, "coverage": cov, "n_answered": k,
                             "error_rate": round(float(risk_k[k - 1]), 4),
                             "accuracy": round(1 - float(risk_k[k - 1]), 4),
                             "macro_f1_answered": round(macro_f1(y[idx], d["pred"][idx]), 4),
                             "threshold_msp": round(float(d["msp"][order][k - 1]), 6),
                             "threshold_margin": round(float(d["margin"][order][k - 1]), 3)})
            s = {"model": m, "score": score, "aurc": round(float(risk_k.mean()), 4),
                 "error_rate_full": round(float(risk_k[-1]), 4)}
            for t in RISK_TARGETS:
                ok = np.where(risk_k <= t)[0]
                s[f"coverage_at_risk_{int(t * 100)}pct"] = round(
                    (ok[-1] + 1) / N, 4) if len(ok) else 0.0
            summ.append(s)

    table, summary = pd.DataFrame(rows), pd.DataFrame(summ)
    table.to_csv(OUT_DIR / "selective_prediction.csv", index=False)
    summary.to_csv(OUT_DIR / "selective_prediction_summary.csv", index=False)

    # ---- merchant-cluster bootstrap (same resampled rows for every model) ----
    rng = np.random.default_rng(args.seed)
    cidx = cluster_index(clusters)
    boot = {(m, c): [] for m in info for c in BOOT_COVERAGES}
    for _ in range(args.n_boot):
        rows_b = np.concatenate(
            [cidx[i] for i in rng.integers(0, len(cidx), len(cidx))])
        nb = len(rows_b)
        for m, d in info.items():
            order = ranking(d["msp"][rows_b], d["margin"][rows_b], "msp")
            cum = np.cumsum(d["wrong"][rows_b][order]) / np.arange(1, nb + 1)
            for c in BOOT_COVERAGES:
                boot[(m, c)].append(cum[int(np.ceil(c * nb)) - 1])
    brow = []
    for c in BOOT_COVERAGES:
        for m in info:
            v = np.array(boot[(m, c)])
            brow.append({"model": m, "coverage": c, "error_rate_mean": round(v.mean(), 4),
                         "ci_low": round(np.percentile(v, 2.5), 4),
                         "ci_high": round(np.percentile(v, 97.5), 4)})
        if {"logistic_regression", "distilbert_finetuned"} <= set(info):
            diff = np.array(boot[("logistic_regression", c)]) - \
                np.array(boot[("distilbert_finetuned", c)])
            brow.append({"model": "LogReg minus DistilBERT (error rate)", "coverage": c,
                         "error_rate_mean": round(diff.mean(), 4),
                         "ci_low": round(np.percentile(diff, 2.5), 4),
                         "ci_high": round(np.percentile(diff, 97.5), 4)})
    bootdf = pd.DataFrame(brow)
    bootdf.to_csv(OUT_DIR / "selective_prediction_bootstrap.csv", index=False)

    # ---- figure ----
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6), sharey=True)
    for ax, score, title in zip(axes, ("msp", "margin"),
                                ("Confidence = max probability", "Confidence = log-margin")):
        ks = np.arange(1, N + 1)
        keep = ks >= int(0.3 * N)
        for m in info:
            ax.plot(ks[keep] / N, 100 * curves[(m, score)][keep], color=COLORS.get(m, "0.3"),
                    lw=1.8, ls="-" if m == "distilbert_finetuned" else "--",
                    label=DISPLAY.get(m, m))
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("coverage (share of transactions answered)")
        ax.set_xlim(0.3, 1.0)
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("error rate among answered (%)")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle(
        "Risk-coverage on unseen merchants (OOD test set)", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "selective_prediction.png", dpi=200)
    plt.close(fig)

    pd.set_option("display.width", 200)
    print("=== error rate (%) among answered rows, score = msp ===")
    wide = table[table.score == "msp"].pivot(
        index="coverage", columns="model", values="error_rate") * 100
    print(wide.sort_index(ascending=False).round(2).to_string())
    print("\n=== summary ===")
    print(summary.to_string(index=False))
    print("\n=== cluster bootstrap (msp) ===")
    print(bootdf.to_string(index=False))
    print(f"\nSaved to {OUT_DIR}/")


if __name__ == "__main__":
    main()
