"""
Manual review step of the merchant-cluster audit (local, CPU).

merchant_cluster_audit.py flags OOD clusters whose first word also starts a training key. That rule
catches real leaks (NETFLIX ~ NETFLIX ACH, CHEVRON ~ CHEVRON UK, LYFT TRIP ~ LYFT STORE) but also generic
words (PREAUTHORIZED, MONTHLY, CASH, UNITED, STATE). This script lets YOU decide, for the largest flagged
clusters, whether the OOD merchant is the same brand as the closest training merchant.

Step 1 (export):   uv run python src/eval/merchant_audit_review.py --export 200
    -> reports/robustness/audit/audit_review.csv  (largest flagged clusters first, empty column same_brand)
Step 2      :      open it in Excel / VS Code, write  y  in same_brand when the OOD key and nearest_train_key
                   are the same merchant or brand (NETFLIX / NETFLIX ACH = y; HOME DEPOT / OFFICE DEPOT = n;
                   PREAUTHORIZED WITHDRAWAL / PREAUTHORIZED DEPOSIT = n). Leave unclear ones empty. Save as CSV.
Step 3 (report):   uv run python src/eval/merchant_audit_review.py --labels reports/robustness/audit/audit_review.csv
    -> share of OOD rows confirmed as seen brands, macro F1 of every run on all OOD rows / without the confirmed
       clusters / on the confirmed clusters only, and DistilBERT - LR and MiniLM - LR differences without them
       (merchant-cluster bootstrap). Output: reports/robustness/audit/audit_reviewed_f1.csv, audit_reviewed_summary.txt
Only reviewed clusters can be removed, so the cleaned set is a conservative estimate of "truly unseen" merchants;
the script prints which share of the flagged rows was reviewed.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.eval.robust_common import OUT_DIR, PROB_DIR, load_probs, load_split, macro_f1  # noqa: E402

AUDIT = OUT_DIR / "audit"
MODELS = ["logistic_regression", "linear_svm", "multinomial_nb", "random_forest",
          "gradient_boosting", "frozen_embedding_logreg", "distilbert_finetuned", "minilm_finetuned"]


def export(n):
    d = pd.read_csv(AUDIT / "audit_clusters.csv")
    d = d[d.flag_cluster]
    g = (d.sort_values("rows", ascending=False)
          .groupby("cluster", as_index=False)
          .agg(ood_key=("key", "first"), nearest_train_key=("nearest_ratio", "first"), ratio=("ratio", "first"),
               rows=("rows", "sum")))
    g = g.sort_values("rows", ascending=False).head(n)
    g["same_brand"] = ""
    g.to_csv(AUDIT / "audit_review.csv", index=False)
    print(f"Wrote {AUDIT / 'audit_review.csv'}: {len(g)} clusters, {int(g.rows.sum())} OOD rows. "
          f"Write y in same_brand for same-brand pairs, then run with --labels.")


def report(path, n_boot, seed):
    lab = pd.read_csv(path, dtype={"same_brand": str}).fillna(
        {"same_brand": ""})
    yes = set(lab.loc[lab.same_brand.str.strip().str.lower().isin(
        ["y", "yes", "1", "true"]), "cluster"])
    no = set(lab.loc[lab.same_brand.str.strip().str.lower().isin(
        ["n", "no", "0", "false"]), "cluster"])
    _, y, _, clusters = load_split("ood")
    cl = np.asarray(clusters)
    leaked = np.isin(cl, list(yes))
    flagged_rows = pd.read_csv(
        AUDIT / "audit_clusters.csv").query("flag_cluster").rows.sum()
    lines = [f"Reviewed clusters: {len(lab)} ({len(yes)} same brand = y, {len(no)} different = n, "
             f"{len(lab) - len(yes) - len(no)} unclear/empty)",
             f"Confirmed seen-brand rows: {int(leaked.sum())} of {len(y)} ({100 * leaked.mean():.1f}% of OOD rows)",
             f"Reviewed clusters cover {100 * lab.rows.sum() / flagged_rows:.0f}% of the rows flagged by the audit"]
    print("\n".join(lines))

    runs = {}
    for m in MODELS:
        if (PROB_DIR / f"{m}_ood.npy").exists():
            runs[m if "finetuned" not in m else f"{m} (reported)"] = load_probs(
                m, "ood")
    for pf in sorted((OUT_DIR / "probs").glob("*_seed*_ood.npy")):
        if pf.name.startswith(("distilbert", "minilm")):
            runs[pf.stem.replace("_ood", "").replace(
                "_seed", " seed ")] = np.load(pf).astype(np.float64)
    allm, keep = np.ones(len(y), bool), ~leaked

    def f1(p, m):
        return macro_f1(y[m], p.argmax(1)[m]) if m.sum() else np.nan

    tab = pd.DataFrame([{"run": n, "f1_all": f1(p, allm), "f1_without_confirmed": f1(p, keep),
                         "f1_confirmed_only": f1(p, leaked)} for n, p in runs.items()])
    tab["change"] = tab.f1_without_confirmed - tab.f1_all
    tab.round(4).to_csv(AUDIT / "audit_reviewed_f1.csv", index=False)
    pd.set_option("display.width", 200)
    print("\n" + tab.round(4).to_string(index=False))

    rng = np.random.default_rng(seed)
    uniq = pd.unique(cl[keep])
    idx = {c: np.flatnonzero(cl == c) for c in uniq}
    preds = {n: p.argmax(1) for n, p in runs.items()}
    pairs = [n for n in runs if n.startswith(("distilbert", "minilm"))]
    boot = {n: [] for n in pairs}
    for _ in range(n_boot):
        ids = np.concatenate(
            [idx[c] for c in rng.choice(uniq, size=len(uniq), replace=True)])
        base = macro_f1(y[ids], preds["logistic_regression"][ids])
        for n in pairs:
            boot[n].append(macro_f1(y[ids], preds[n][ids]) - base)
    lines2 = ["", f"Difference to Logistic Regression without the confirmed clusters ({int(keep.sum())} rows), "
              f"{n_boot} cluster-bootstrap resamples:"]
    for n in pairs:
        pt = f1(runs[n], keep) - f1(runs["logistic_regression"], keep)
        full = f1(runs[n], allm) - f1(runs["logistic_regression"], allm)
        lo, hi = np.percentile(boot[n], [2.5, 97.5])
        lines2.append(
            f"  {n:34s} {100 * pt:+.1f} pts (95% CI {100 * lo:+.1f} to {100 * hi:+.1f})   [all OOD rows: {100 * full:+.1f}]")
    print("\n".join(lines2))
    (AUDIT / "audit_reviewed_summary.txt").write_text("\n".join(lines + lines2) + "\n")
    print(
        f"\nSaved audit_reviewed_f1.csv, audit_reviewed_summary.txt to {AUDIT}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", type=int, default=None,
                    help="write audit_review.csv with the N largest flagged clusters")
    ap.add_argument("--labels", default=None,
                    help="the filled-in audit_review.csv")
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    if a.export:
        export(a.export)
    elif a.labels:
        report(a.labels, a.n_boot, a.seed)
    else:
        ap.error("use --export N or --labels FILE")
