"""
Are the confidence results (selective prediction, temperature
scaling, hybrid cascade) specific to the one reported DistilBERT run?

Collects the key numbers from the outputs of
    selective_prediction.py / temperature_scaling.py / hybrid_cascade.py
for the reported run (reports/robustness/) and for every extra seed
(reports/robustness/seed_runs/seed<N>/), and prints one table with a row per
run plus mean, SD, min and max over runs. Logistic Regression is identical in
every run (deterministic), so its numbers are the same on every row.

Run from the project root (after run_seed_sweep.ps1):
    uv run python src/eval/seed_sweep_summary.py
Output: reports/robustness/seed_sweep_summary.csv
"""

import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.eval.robust_common import OUT_DIR  # noqa: E402

BERT, LR = "distilbert_finetuned", "logistic_regression"


def collect(folder: Path) -> dict:
    row = {}
    sel = pd.read_csv(folder / "selective_prediction.csv")
    summ = pd.read_csv(folder / "selective_prediction_summary.csv")
    for m, tag in ((BERT, "bert"), (LR, "lr")):
        s = sel[(sel.model == m) & (sel.score == "msp")].set_index("coverage")
        row[f"{tag}_err_cov100_%"] = 100 * s.loc[1.0, "error_rate"]
        row[f"{tag}_err_cov80_%"] = 100 * s.loc[0.8, "error_rate"]
        row[f"{tag}_err_cov50_%"] = 100 * s.loc[0.5, "error_rate"]
        a = summ[(summ.model == m) & (summ.score == "msp")].iloc[0]
        row[f"{tag}_aurc"] = a["aurc"]
        row[f"{tag}_cov_at_5%risk"] = a["coverage_at_risk_5pct"]

    t = pd.read_csv(folder / "temperature_scaling_summary.csv")
    for m, tag in ((BERT, "bert"), (LR, "lr")):
        raw = t[(t.model == m) & (t.condition == "raw")].iloc[0]
        ood = t[(t.model == m) & (t.condition ==
                                  "T fitted on OOD clusters")].iloc[0]
        row[f"{tag}_ece_raw"], row[f"{tag}_ece_T_ood"] = raw["ece_mean"], ood["ece_mean"]
        row[f"{tag}_nll_raw"], row[f"{tag}_nll_T_ood"] = raw["nll_mean"], ood["nll_mean"]
        row[f"{tag}_T_ood"] = ood["T_mean"]

    h = pd.read_csv(folder / "hybrid_cascade_summary.csv", index_col=0)["mean"]
    for k in ("f1_logreg", "f1_distilbert", "f1_cascade", "f1_random_routing", "eval_fallback",
              "logreg_errors_bypassing_bert"):
        row[f"hyb_{k}"] = h[k]
    return row


def main():
    rows = {"reported run (seed 42)": collect(OUT_DIR)}
    seed_dirs = sorted((OUT_DIR / "seed_runs").glob("seed*"),
                       key=lambda p: int(re.sub(r"\D", "", p.name) or 0))
    for d in seed_dirs:
        if (d / "hybrid_cascade_summary.csv").exists():
            n = int(re.sub(r"\D", "", d.name))
            rows[f"seed {n}"] = collect(d)

    df = pd.DataFrame(rows).T
    stats = pd.DataFrame({"mean": df.mean(), "sd": df.std(
        ddof=1), "min": df.min(), "max": df.max()}).T
    out = pd.concat([df, stats]).round(4)
    out.to_csv(OUT_DIR / "seed_sweep_summary.csv")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)
    groups = {
        "Selective prediction (error rate %, area under risk-coverage curve, coverage at 5% risk)":
            [c for c in out.columns if "err_cov" in c or "aurc" in c or "cov_at" in c],
        "Temperature scaling (T fitted on held-out OOD clusters; mean over splits)":
            [c for c in out.columns if "ece" in c or "nll" in c or c.endswith(
                "_T_ood")],
        "Hybrid cascade (evaluation halves, mean over splits)":
            [c for c in out.columns if c.startswith("hyb_")],
    }
    for title, cols in groups.items():
        print(f"\n=== {title} ===")
        print(out[cols].T.to_string())
    print(f"\nSaved to {OUT_DIR / 'seed_sweep_summary.csv'}")


if __name__ == "__main__":
    main()
