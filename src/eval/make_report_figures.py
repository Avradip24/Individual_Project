"""
SmartSpend -- report figures that show ALL DistilBERT runs (reported run + extra seeds).

The single-run figures written by selective_prediction.py / hybrid_cascade.py show
only the reported run; the seed sweep showed that run is not representative for the
confidence results. This script redraws them with every run:

  selective_prediction_seeds.png   risk-coverage curves, Logistic Regression + every DistilBERT run
  hybrid_frontier_seeds.png        macro F1 vs share sent to DistilBERT, every run (descriptive;
                                   no threshold is chosen from these curves)
  temperature_seeds.png            ECE and NLL before / after temperature scaling, every run

It only reads files that already exist (probabilities, per-seed frontier CSVs and
seed_sweep_summary.csv). Run from the project root, after run_seed_sweep.ps1:
    uv run python src/eval/make_report_figures.py
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.eval.robust_common import OUT_DIR, SEED_OVERRIDE, load_probs, load_split, log_margin  # noqa: E402

BLUE, BLUE_LIGHT, ORANGE = "#1f4e8c", "#7fa8d6", "#d9731a"
BERT = "distilbert_finetuned"


def seeds_found():
    return sorted(int(p.stem.split("_seed")[1].split("_")[0])
                  for p in (OUT_DIR / "probs").glob("distilbert_seed*_ood.npy"))


def risk_curve(p, y):
    msp, margin = p.max(1), log_margin(p)
    order = np.lexsort((-margin, -msp))
    wrong = (p.argmax(1) != y)[order]
    return np.cumsum(wrong) / np.arange(1, len(y) + 1)


def style(ax):
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)


def fig_selective(seeds):
    _, y, _, _ = load_split("ood")
    N = len(y)
    ks = np.arange(1, N + 1)
    keep = ks >= int(0.3 * N)
    fig, ax = plt.subplots(figsize=(5.4, 3.7))
    ax.plot(ks[keep] / N, 100 * risk_curve(load_probs("logistic_regression", "ood"), y)[keep],
            color=ORANGE, ls="--", lw=2.0, label="Logistic Regression")
    for i, s in enumerate(seeds):
        SEED_OVERRIDE[BERT] = ("distilbert", s)
        ax.plot(ks[keep] / N, 100 * risk_curve(load_probs(BERT, "ood"), y)[keep], color=BLUE_LIGHT,
                lw=1.1, label="DistilBERT, extra seeds" if i == 0 else None)
    SEED_OVERRIDE.pop(BERT, None)
    ax.plot(ks[keep] / N, 100 * risk_curve(load_probs(BERT, "ood"), y)[keep], color=BLUE, lw=2.0,
            label="DistilBERT, reported run")
    ax.set_xlabel("coverage (share of transactions answered)")
    ax.set_ylabel("error rate among answered (%)")
    ax.set_xlim(0.3, 1.0)
    style(ax)
    ax.legend(frameon=False, fontsize=8, loc="upper center")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "selective_prediction_seeds.png", dpi=200)
    plt.close(fig)


def fig_frontier(seeds):
    fig, ax = plt.subplots(figsize=(5.4, 4.0))
    base = pd.read_csv(OUT_DIR / "hybrid_cascade_frontier.csv")
    lr_only = base.macro_f1.iloc[0]
    for i, s in enumerate(seeds):
        f = OUT_DIR / "seed_runs" / f"seed{s}" / "hybrid_cascade_frontier.csv"
        if f.exists():
            d = pd.read_csv(f)
            ax.plot(100 * d.fallback_rate, d.macro_f1, color=BLUE_LIGHT, lw=1.1,
                    label="LR first, DistilBERT fallback: extra seeds" if i == 0 else None)
    ax.plot(100 * base.fallback_rate, base.macro_f1, color=BLUE, lw=2.0,
            label="LR first, DistilBERT fallback: reported run")
    ax.axhline(lr_only, color=ORANGE, ls="--", lw=1.4,
               label="Logistic Regression only")
    ax.set_xlabel("share of transactions sent to DistilBERT (%)")
    ax.set_ylabel("macro F1, all OOD rows")
    ax.set_xlim(0, 100)
    style(ax)
    h, lab = ax.get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=1, frameon=False, fontsize=7.5)
    fig.tight_layout(rect=[0, 0.17, 1, 1])
    fig.savefig(OUT_DIR / "hybrid_frontier_seeds.png", dpi=200)
    plt.close(fig)


def fig_temperature():
    d = pd.read_csv(OUT_DIR / "seed_sweep_summary.csv", index_col=0)
    d = d[d.index.str.startswith(("reported", "seed "))]
    labels = ["reported" if i.startswith("reported") else i for i in d.index]
    x = np.arange(len(d))
    fig, axes = plt.subplots(2, 1, figsize=(5.4, 5.6), sharex=True)
    for ax, key, title in zip(axes, ("ece", "nll"), ("ECE (lower = better)", "NLL (lower = better)")):
        for xi, (_, r) in zip(x, d.iterrows()):
            ax.plot([xi, xi], [r[f"bert_{key}_raw"],
                    r[f"bert_{key}_T_ood"]], color="0.6", lw=1)
        ax.scatter(x, d[f"bert_{key}_raw"], facecolor="white", edgecolor=BLUE, s=42, zorder=3,
                   label="DistilBERT, raw")
        ax.scatter(x, d[f"bert_{key}_T_ood"], color=BLUE, s=42, zorder=3,
                   label="DistilBERT, T fitted on held-out OOD clusters")
        ax.axhline(d[f"lr_{key}_raw"].iloc[0], color=ORANGE,
                   ls="--", lw=1.4, label="Logistic Regression, raw")
        ax.axhline(d[f"lr_{key}_T_ood"].iloc[0], color=ORANGE,
                   ls=":", lw=1.4, label="Logistic Regression, after T")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_ylabel(title, fontsize=9)
        ax.set_ylim(bottom=0)
        style(ax)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=1, frameon=False, fontsize=8)
    fig.suptitle(
        "Temperature scaling on held-out OOD clusters (mean over 20 splits per run)", fontsize=9)
    fig.tight_layout(rect=[0, 0.14, 1, 0.96])
    fig.savefig(OUT_DIR / "temperature_seeds.png", dpi=200)
    plt.close(fig)


def main():
    seeds = seeds_found()
    print(f"DistilBERT extra seeds: {seeds}")
    fig_selective(seeds)
    fig_frontier(seeds)
    fig_temperature()
    print(
        f"Saved selective_prediction_seeds.png, hybrid_frontier_seeds.png, temperature_seeds.png to {OUT_DIR}/")


if __name__ == "__main__":
    main()
