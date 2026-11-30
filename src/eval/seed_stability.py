"""
Seed stability of the fine-tuned transformers.

Reads the probability files written by train_transformer_seeds.py
(reports/robustness/probs/<model>_seed<k>_{ood,test}.npy) and compares them with
the originally reported run (reports/calibration/probs/<model>_{ood,test}.npy).

Reports, per transformer: OOD and in-distribution macro F1 for every run, then
mean, sample standard deviation (ddof=1), min and max; the gap to Logistic
Regression in every run; and the rank among the eight models in every run
(the transformer's own entry is replaced by the run being checked, the other
seven keep their single reported value).

The classical models are deterministic given the data (Logistic Regression uses
lbfgs, TF-IDF and the hand features have no randomness), so they have no seed
spread to report.

Run from the project root:
    uv run python src/eval/seed_stability.py
Outputs: reports/robustness/seed_stability_runs.csv, seed_stability_summary.csv
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.eval.robust_common import OUT_DIR, PROB_DIR, load_probs, load_split, macro_f1  # noqa: E402

SEED_DIR = OUT_DIR / "probs"
TRANSFORMERS = {"distilbert_finetuned": "distilbert",
                "minilm_finetuned": "minilm"}
ALL_MODELS = ["logistic_regression", "multinomial_nb", "linear_svm", "random_forest",
              "gradient_boosting", "frozen_embedding_logreg",
              "distilbert_finetuned", "minilm_finetuned"]


def f1_of(probs, y):
    return macro_f1(y, probs.argmax(1))


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _, y_ood, _, _ = load_split("ood")
    _, y_test, _, _ = load_split("test")

    reported = {m: {"ood": f1_of(load_probs(m, "ood"), y_ood),
                    "test": f1_of(load_probs(m, "test"), y_test)}
                for m in ALL_MODELS if (PROB_DIR / f"{m}_ood.npy").exists()}
    lr_ood = reported["logistic_regression"]["ood"]

    run_rows, summary_rows = [], []
    for model, short in TRANSFORMERS.items():
        if model not in reported:
            continue
        runs = [("reported run (seed 42)", reported[model]
                 ["ood"], reported[model]["test"])]
        for ood_file in sorted(SEED_DIR.glob(f"{short}_seed*_ood.npy"),
                               key=lambda p: int(p.stem.split("_seed")[1].split("_")[0])):
            seed = int(ood_file.stem.split("_seed")[1].split("_")[0])
            test_file = SEED_DIR / f"{short}_seed{seed}_test.npy"
            if not test_file.exists():
                continue
            runs.append((f"seed {seed}",
                         f1_of(np.load(ood_file).astype(np.float64), y_ood),
                         f1_of(np.load(test_file).astype(np.float64), y_test)))

        others = {m: v["ood"] for m, v in reported.items() if m != model}
        for label, ood, test in runs:
            rank = 1 + sum(v > ood for v in others.values())
            run_rows.append({"model": model, "run": label, "ood_macro_f1": round(ood, 4),
                             "test_macro_f1": round(test, 4),
                             "gap_to_logreg_ood": round(ood - lr_ood, 4),
                             "rank_of_8_ood": rank})

        d = pd.DataFrame([r for r in run_rows if r["model"] == model])
        ood = d["ood_macro_f1"].to_numpy()
        def sd(v): return float(np.std(v, ddof=1)) if len(v) > 1 else float("nan")  # noqa: E731
        summary_rows.append({
            "model": model, "n_runs": len(d),
            "ood_mean": round(ood.mean(), 4), "ood_sd": round(sd(ood), 4),
            "ood_min": round(ood.min(), 4), "ood_max": round(ood.max(), 4),
            "test_mean": round(d["test_macro_f1"].mean(), 4),
            "test_sd": round(sd(d["test_macro_f1"].to_numpy()), 4),
            "gap_to_logreg_mean": round(d["gap_to_logreg_ood"].mean(), 4),
            "gap_to_logreg_min": round(d["gap_to_logreg_ood"].min(), 4),
            "best_rank": int(d["rank_of_8_ood"].min()), "worst_rank": int(d["rank_of_8_ood"].max()),
            "beats_logreg_in_all_runs": bool((d["gap_to_logreg_ood"] > 0).all()),
        })

    runs_df, summary = pd.DataFrame(run_rows), pd.DataFrame(summary_rows)
    runs_df.to_csv(OUT_DIR / "seed_stability_runs.csv", index=False)
    summary.to_csv(OUT_DIR / "seed_stability_summary.csv", index=False)
    # ---- figure: every run as a dot, mean +/- SD, Logistic Regression as a line ----
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    colors = {"distilbert_finetuned": "#2a6fbb", "minilm_finetuned": "#4d9a5b"}
    names = {
        "distilbert_finetuned": "DistilBERT\n(fine-tuned)", "minilm_finetuned": "MiniLM\n(fine-tuned)"}
    for i, m in enumerate(TRANSFORMERS):
        d = runs_df[runs_df.model == m]
        if d.empty:
            continue
        rep = d.run.str.startswith("reported")
        jitter = np.linspace(-0.12, 0.12, len(d))
        ax.scatter(i + jitter[~rep.to_numpy()], d.ood_macro_f1[~rep],
                   color=colors[m], s=28, zorder=3, label="extra seed" if i == 0 else None)
        ax.scatter(i + jitter[rep.to_numpy()], d.ood_macro_f1[rep], color=colors[m], s=60, marker="D", zorder=3,
                   edgecolor="black", label="reported run" if i == 0 else None)
        mu, sd_ = d.ood_macro_f1.mean(), d.ood_macro_f1.std(ddof=1)
        ax.errorbar(i + 0.28, mu, yerr=sd_, color="black",
                    capsize=4, lw=1.2, marker="_", ms=10)
    ax.axhline(lr_ood, color="#d9731a", ls="--",
               lw=1.3, label="Logistic Regression")
    ax.set_xticks(range(len(TRANSFORMERS)))
    ax.set_xticklabels([names[m] for m in TRANSFORMERS], fontsize=8)
    ax.set_xlim(-0.5, len(TRANSFORMERS) - 0.4)
    ax.set_ylabel("OOD macro F1")
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "seed_stability.png", dpi=200)
    plt.close(fig)

    print(f"Logistic Regression OOD macro F1 (deterministic): {lr_ood:.4f}\n")
    print(runs_df.to_string(index=False))
    print("\n=== summary ===")
    print(summary.to_string(index=False))
    print(f"\nSaved to {OUT_DIR}/")


if __name__ == "__main__":
    main()
