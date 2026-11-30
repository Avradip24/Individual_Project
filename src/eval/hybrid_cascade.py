"""
Hybrid cascade: Logistic Regression first, DistilBERT as fallback.

Rule: run Logistic Regression. If its confidence (max probability) is at least
tau, keep its answer; otherwise run DistilBERT and use that answer.

Honest protocol (no tuning on the evaluated rows):
  1. The OOD merchant clusters are split into two disjoint halves.
  2. tau is chosen on the CALIBRATION half only: the smallest fallback rate whose
     macro F1 stays within --tolerance of DistilBERT-only on that same half
     (if no tau achieves that, the tau with the best macro F1 is taken).
  3. tau is then frozen and applied to the untouched EVALUATION half.
  4. Steps 1-3 are repeated with many random cluster splits; mean and standard
     deviation are reported.

Also reported on the evaluation half: Logistic Regression alone, DistilBERT alone,
a random-routing baseline with the same fallback rate (is the confidence signal
better than chance?), the oracle that always picks the better of the two models
(upper bound), and the share of Logistic Regression's errors that are confident
enough to bypass DistilBERT. Those confident errors can never be corrected by
this design.

Latency (optional): pass the measured milliseconds per transaction of each
model; expected cost = LR time + fallback rate * DistilBERT time (LR always runs).

Run from the project root:
    uv run python src/eval/hybrid_cascade.py
    uv run python src/eval/hybrid_cascade.py --lr-ms 0.1 --bert-ms 12 --tolerance 0.01
Outputs (reports/robustness/): hybrid_cascade_repeats.csv, hybrid_cascade_summary.csv,
hybrid_cascade_frontier.csv, hybrid_cascade.png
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
    add_common_args,
    apply_common_args,
    cluster_halves,
    load_probs,
    load_split,
    macro_f1,
)

# candidate fallback rates 0%, 2.5%, ... 100%
QUANTILES = np.linspace(0.0, 1.0, 41)


def cascade_pred(conf_lr, pred_lr, pred_bert, tau):
    use_lr = conf_lr >= tau
    return np.where(use_lr, pred_lr, pred_bert), 1.0 - use_lr.mean()


def choose_tau(conf_lr, pred_lr, pred_bert, y, tolerance):
    """Smallest fallback rate whose macro F1 >= DistilBERT-only F1 - tolerance."""
    target = macro_f1(y, pred_bert) - tolerance
    best_any, cands = None, []
    for q in QUANTILES:
        tau = np.quantile(conf_lr, q) if q < 1.0 else np.inf
        pred, fb = cascade_pred(conf_lr, pred_lr, pred_bert, tau)
        f1 = macro_f1(y, pred)
        cands.append((fb, f1, tau))
        if best_any is None or f1 > best_any[1]:  # pylint: disable=unsubscriptable-object
            best_any = (fb, f1, tau)
    ok = [c for c in cands if c[1] >= target]
    return min(ok, key=lambda c: c[0]) if ok else best_any


def main():
    global OUT_DIR
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    ap.add_argument("--tolerance", type=float, default=0.01,
                    help="allowed macro-F1 loss versus DistilBERT-only on the calibration half")
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lr-ms", type=float, default=None,
                    help="Logistic Regression ms per transaction")
    ap.add_argument("--bert-ms", type=float, default=None,
                    help="DistilBERT ms per transaction")
    args = ap.parse_args()
    OUT_DIR = apply_common_args(args)

    _, y, _, clusters = load_split("ood")
    p_lr, p_bert = load_probs("logistic_regression", "ood"), load_probs(
        "distilbert_finetuned", "ood")
    conf_lr, pred_lr, pred_bert = p_lr.max(1), p_lr.argmax(1), p_bert.argmax(1)
    rng = np.random.default_rng(args.seed)

    rows = []
    for r in range(args.repeats):
        calib, ev = cluster_halves(clusters, rng)
        fb_c, f1_c, tau = choose_tau(conf_lr[calib], pred_lr[calib], pred_bert[calib],
                                     y[calib], args.tolerance)
        pred, fb = cascade_pred(conf_lr[ev], pred_lr[ev], pred_bert[ev], tau)
        yv, lr_ok, bert_ok = y[ev], pred_lr[ev] == y[ev], pred_bert[ev] == y[ev]

        # random routing with the same fallback rate (average of 5 draws)
        rand_f1 = np.mean([macro_f1(yv, np.where(rng.random(ev.sum()) < fb, pred_bert[ev], pred_lr[ev]))
                           for _ in range(5)])
        # LR if right or both wrong
        oracle = np.where(lr_ok | ~bert_ok, pred_lr[ev], pred_bert[ev])
        lr_wrong = ~lr_ok
        row = {"repeat": r, "tau": round(float(tau), 4) if np.isfinite(tau) else np.inf,
               "calib_fallback": round(fb_c, 4), "calib_f1_cascade": round(f1_c, 4),
               "eval_fallback": round(fb, 4),
               "f1_logreg": macro_f1(yv, pred_lr[ev]), "f1_distilbert": macro_f1(yv, pred_bert[ev]),
               "f1_cascade": macro_f1(yv, pred), "f1_random_routing": float(rand_f1),
               "f1_oracle": macro_f1(yv, oracle),
               "acc_cascade": float((pred == yv).mean()),
               "logreg_errors_bypassing_bert": float((lr_wrong & (conf_lr[ev] >= tau)).sum() / max(lr_wrong.sum(), 1)),
               "n_eval": int(ev.sum())}
        if args.lr_ms is not None and args.bert_ms is not None:
            row["expected_ms"] = args.lr_ms + fb * args.bert_ms
            row["distilbert_only_ms"] = args.bert_ms
        rows.append(row)

    rep = pd.DataFrame(rows)
    rep.to_csv(OUT_DIR / "hybrid_cascade_repeats.csv", index=False)
    cols = [c for c in rep.columns if c not in ("repeat", "n_eval")]
    summary = pd.DataFrame({"mean": rep[cols].replace(np.inf, np.nan).mean(),
                            "sd": rep[cols].replace(np.inf, np.nan).std(ddof=1)}).round(4)
    summary.to_csv(OUT_DIR / "hybrid_cascade_summary.csv")
    pd.set_option("display.width", 200)
    print(
        f"tolerance = {args.tolerance}, {args.repeats} random cluster splits\n")
    print(summary.to_string())

    # ---- frontier on all OOD rows (descriptive only: tau is NOT chosen from this) ----
    fr = []
    for q in QUANTILES:
        tau = np.quantile(conf_lr, q) if q < 1.0 else np.inf
        pred, fb = cascade_pred(conf_lr, pred_lr, pred_bert, tau)
        fr.append({"fallback_rate": round(fb, 4), "macro_f1": round(macro_f1(y, pred), 4),
                   "accuracy": round(float((pred == y).mean()), 4)})
    frontier = pd.DataFrame(fr)
    frontier.to_csv(OUT_DIR / "hybrid_cascade_frontier.csv", index=False)

    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.plot(100 * frontier.fallback_rate, frontier.macro_f1, color="#2a6fbb", lw=1.8,
            label="LR first, DistilBERT fallback")
    ax.axhline(macro_f1(y, pred_bert), color="#2a6fbb",
               ls=":", lw=1, label="DistilBERT only")
    ax.axhline(macro_f1(y, pred_lr), color="#d9731a", ls="--",
               lw=1, label="Logistic Regression only")
    ax.scatter(100 * rep.eval_fallback.mean(), rep.f1_cascade.mean(), color="black", zorder=3, s=25,
               label="chosen on calibration clusters\n(mean over splits)")
    ax.set_xlabel("share of transactions sent to DistilBERT (%)")
    ax.set_ylabel("OOD macro F1")
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "hybrid_cascade.png", dpi=200)
    plt.close(fig)
    print(f"\nSaved to {OUT_DIR}/")


if __name__ == "__main__":
    main()
