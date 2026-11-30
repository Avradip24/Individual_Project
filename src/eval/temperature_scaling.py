"""
Cluster-aware temperature scaling.

Temperature scaling divides the logits by one number T > 0 before the softmax.
It changes confidence, never the predicted class, so accuracy and macro F1 stay
exactly the same. T is fitted by minimising negative log-likelihood (NLL).

Three conditions are compared on the SAME held-out evaluation rows:
  raw         probabilities as delivered by the model
  T (ID)      T fitted on the in-distribution test split. (Validation-set
              probabilities were not cached, so the in-distribution test split
              stands in for the validation set; it is never part of the OOD
              evaluation.) This is what a standard "calibrate on validation
              data" recipe would do.
  T (OOD)     T fitted on a calibration half of the OOD merchant clusters, then
              evaluated on the other half. Clusters are split, never rows, so
              no merchant appears on both sides. Repeated with many random
              splits; mean and standard deviation are reported.

log(probability) is used instead of logits (softmax(log p / T) = softmax(z / T)),
so no raw logits are needed.

Run from the project root:
    uv run python src/eval/temperature_scaling.py
Outputs (reports/robustness/): temperature_scaling_repeats.csv,
temperature_scaling_summary.csv, temperature_reliability.png
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import minimize_scalar  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.eval.robust_common import (  # noqa: E402
    DISPLAY,
    add_common_args,
    apply_common_args,
    apply_temperature,
    cluster_halves,
    ece,
    load_probs,
    load_split,
    nll,
)


def fit_temperature(p, y) -> float:
    def f(logT): return nll(apply_temperature(p, float(np.exp(logT))), y)  # noqa: E731
    res = minimize_scalar(f, bounds=(np.log(0.05), np.log(50.0)), method="bounded",
                          options={"xatol": 1e-4})
    return float(np.exp(res.x))


def metrics(p, y):
    conf, wrong = p.max(1), p.argmax(1) != y
    return {"ece": ece(p, y), "nll": nll(p, y), "mean_confidence": float(conf.mean()),
            "errors_above_0.9": float((conf[wrong] > 0.9).mean()) if wrong.any() else np.nan}


def reliability_points(p, y, n_bins=10, min_count=30):
    conf, correct = p.max(1), (p.argmax(1) == y).astype(float)
    ids = np.digitize(conf, np.linspace(0, 1, n_bins + 1)[1:-1])
    pts = []
    for b in range(n_bins):
        m = ids == b
        if m.sum() >= min_count:
            pts.append((conf[m].mean(), correct[m].mean(), m.mean()))
    return np.array(pts)


def main():
    global OUT_DIR
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    ap.add_argument("--models", nargs="+",
                    default=["logistic_regression", "distilbert_finetuned"])
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    OUT_DIR = apply_common_args(args)

    _, y, _, clusters = load_split("ood")
    _, y_id, _, _ = load_split("test")
    rng = np.random.default_rng(args.seed)
    splits = [cluster_halves(clusters, rng) for _ in range(args.repeats)]
    print(f"{args.repeats} random cluster-disjoint splits; calibration half sizes: "
          f"{[int(c.sum()) for c, _ in splits[:5]]} ... of {len(y)} rows")

    rows = []
    first_split_points = {}
    for m in args.models:
        p_ood, p_id = load_probs(m, "ood"), load_probs(m, "test")
        T_id = fit_temperature(p_id, y_id)
        for r, (calib, ev) in enumerate(splits):
            T_ood = fit_temperature(p_ood[calib], y[calib])
            for cond, T in (("raw", 1.0), ("T fitted on ID test", T_id), ("T fitted on OOD clusters", T_ood)):
                pe = apply_temperature(p_ood[ev], T)
                rows.append({"model": m, "repeat": r, "condition": cond, "T": round(T, 4),
                             "n_eval": int(ev.sum()), **metrics(pe, y[ev])})
                if r == 0:
                    first_split_points[(m, cond)] = reliability_points(
                        pe, y[ev])
        print(f"{DISPLAY.get(m, m)}: T(ID) = {T_id:.3f}")

    rep = pd.DataFrame(rows)
    rep.to_csv(OUT_DIR / "temperature_scaling_repeats.csv", index=False)
    g = rep.groupby(["model", "condition"], sort=False)
    summary = g.agg(T_mean=("T", "mean"), T_sd=("T", "std"),
                    ece_mean=("ece", "mean"), ece_sd=("ece", "std"),
                    nll_mean=("nll", "mean"), nll_sd=("nll", "std"),
                    mean_confidence=("mean_confidence", "mean"),
                    errors_above_0_9=("errors_above_0.9", "mean")).round(4).reset_index()
    summary.to_csv(OUT_DIR / "temperature_scaling_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print("\n=== evaluation half, mean over splits ===")
    print(summary.to_string(index=False))

    # ---- reliability before/after for split 0 ----
    conds = ["raw", "T fitted on ID test", "T fitted on OOD clusters"]
    fig, axes = plt.subplots(len(args.models), 3, figsize=(8.6, 2.9 * len(args.models)),
                             squeeze=False, sharex=True, sharey=True)
    for i, m in enumerate(args.models):
        for j, c in enumerate(conds):
            ax, pts = axes[i][j], first_split_points[(m, c)]
            ax.plot([0, 1], [0, 1], "--", color="0.6", lw=1)
            if len(pts):
                ax.plot(pts[:, 0], pts[:, 1], color="#2a6fbb", lw=1)
                ax.scatter(pts[:, 0], pts[:, 1], s=20 + 380 * pts[:, 2], color="#2a6fbb",
                           alpha=0.8, edgecolor="white")
            e = rep[(rep.model == m) & (rep.condition == c)
                    & (rep.repeat == 0)].ece.iloc[0]
            ax.set_title(
                f"{DISPLAY.get(m, m)}\n{c}  (ECE {e:.3f})", fontsize=8)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.grid(alpha=0.25)
            ax.spines[["top", "right"]].set_visible(False)
            if i == len(args.models) - 1:
                ax.set_xlabel("mean confidence")
            if j == 0:
                ax.set_ylabel("accuracy")
    fig.suptitle("Reliability on held-out OOD clusters (one random split; bins with <30 rows omitted)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "temperature_reliability.png", dpi=200)
    plt.close(fig)
    print(f"\nSaved to {OUT_DIR}/")


if __name__ == "__main__":
    main()
