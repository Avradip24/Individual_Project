"""
SmartSpend -- merchant-cluster audit of the OOD split (local, CPU, nothing is retrained).

Question: are the "unseen" OOD merchants really unseen? split_dataset.py groups
merchant keys (first two normalized tokens) with a fuzzy ratio >= 85, so two keys of
the SAME brand that are less similar than that (for example "WALMART SUPERCENTER" and
"WALMART NEIGHBORHOOD", or "STARBUCKS" and "STARBUCKS COFFEE") end up in different
clusters, and one cluster can land in training and the other in the OOD set. Those OOD
rows would be easier than a truly new merchant.

For every OOD merchant cluster this script finds the most similar merchant key in the
TRAINING set with two measures (rapidfuzz):
  ratio          plain similarity of the two keys (the split used >= 85 inside one cluster)
  token_set      100 when one key's words are contained in the other's
Two strict rules mark an OOD cluster as "seen brand" (the loose similarity scores are only
reported, because plain string similarity also matches unrelated names such as ZELLE / SEZZLE):
  brand   the first word of its key (>= 4 letters, not a generic word) is also the first word of a
          training key that occurs in at most --max-brand-keys training keys (default 30), so
          LYFT TRIP ~ LYFT STORE, CHEVRON ~ CHEVRON UK, JETBLUE ~ JETBLUE UK count, whereas very
          common words (HOME, NATIONAL, FAMILY) do not
  close   ratio >= --close (default 85) to a training key: a near-duplicate that the greedy
          clustering of split_dataset.py did not merge
It then reports macro F1 of every model (reported run + every extra DistilBERT/MiniLM seed) on
  all OOD rows | clean rows (flagged clusters removed) | flagged rows only
plus a CONTROL: the same F1 on random subsets of OOD clusters of the same size as the clean set
(200 draws), because any subset of merchants differs from the whole. The DistilBERT - Logistic
Regression difference on the clean rows gets a merchant-cluster bootstrap interval.
Probabilities are only read, never recomputed.

Run from the project root:
    uv run python src/eval/merchant_cluster_audit.py
    uv run python src/eval/merchant_cluster_audit.py --ratio 60 --token-set 90   # stricter audit
Needs:  uv add rapidfuzz      (already a dependency of split_dataset.py)
Outputs (reports/robustness/audit/): audit_clusters.csv (every OOD cluster with its closest
training key), audit_f1.csv, audit_summary.txt. The 40 largest flagged pairs (by rows) are printed for a manual check.
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.eval.robust_common import DATA_DIR, OUT_DIR, PROB_DIR, load_probs, load_split, macro_f1  # noqa: E402

MODELS = ["logistic_regression", "linear_svm", "multinomial_nb", "random_forest",
          "gradient_boosting", "frozen_embedding_logreg", "distilbert_finetuned", "minilm_finetuned"]
GENERIC = {"THE", "AND", "PAYMENT", "TRANSFER",
           "ONLINE", "INC", "LLC", "CO", "COM", "STORE", "SHOP"}


def key_column(df: pd.DataFrame) -> pd.Series:
    if "merchant_key" not in df:
        raise SystemExit(
            "merchant_key column missing in the processed CSVs (re-run split_dataset.py)")
    return df["merchant_key"].fillna("").astype(str)


def shared_long_word(a: str, b: str) -> bool:
    wa = {w for w in a.split() if len(w) >= 4 and w not in GENERIC}
    wb = {w for w in b.split() if len(w) >= 4 and w not in GENERIC}
    return bool(wa & wb)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--close", type=float, default=85.0)
    ap.add_argument("--max-brand-keys", type=int, default=30)
    ap.add_argument("--n-control", type=int, default=200)
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    out = OUT_DIR / "audit"
    out.mkdir(parents=True, exist_ok=True)

    ood, y, _, clusters = load_split("ood")
    keys_ood = key_column(ood).to_numpy()
    train = pd.read_csv(DATA_DIR / "train.csv")
    train_keys = sorted({k for k in key_column(train) if k})
    print(f"{len(set(keys_ood))} distinct OOD keys in {len(set(clusters))} clusters; "
          f"{len(train_keys)} distinct training keys")

    # ---- closest training key for every distinct OOD key ----
    rows = []
    for k in sorted(set(keys_ood)):
        if not k:
            rows.append({"key": k, "nearest_ratio": "", "ratio": 0.0,
                        "nearest_tokenset": "", "token_set": 0.0})
            continue
        r = process.extractOne(k, train_keys, scorer=fuzz.ratio)
        t = process.extractOne(k, train_keys, scorer=fuzz.token_set_ratio)
        rows.append(
            {"key": k, "nearest_ratio": r[0], "ratio": r[1], "nearest_tokenset": t[0], "token_set": t[1]})
    kd = pd.DataFrame(rows).set_index("key")
    def first(k): return k.split(" ")[0] if k else ""  # noqa: E731
    tok_count = pd.Series([first(k) for k in train_keys]).value_counts()
    ok_tok = {t for t, c in tok_count.items() if len(
        t) >= 4 and t not in GENERIC and c <= args.max_brand_keys}
    kd["brand_token"] = [first(k) if first(
        k) in ok_tok else "" for k in kd.index]
    kd["flag_brand"] = kd.brand_token != ""
    kd["flag_close"] = kd.ratio >= args.close
    kd["flag"] = kd.flag_brand | kd.flag_close

    # ---- cluster level: flagged if any of its keys is flagged ----
    row_flag_key = pd.Series(keys_ood).map(kd["flag"]).to_numpy()
    cl = pd.DataFrame(
        {"cluster": clusters, "key": keys_ood, "flag": row_flag_key})
    cl_flag = cl.groupby("cluster")["flag"].any()
    flag_row = pd.Series(clusters).map(cl_flag).to_numpy().astype(bool)
    det = (cl.assign(flag_cluster=flag_row).groupby(["cluster", "key"]).agg(rows=("flag", "size"),
           flag_cluster=("flag_cluster", "first")).reset_index().merge(kd, left_on="key", right_index=True))
    det.sort_values(["flag_cluster", "ratio"], ascending=False).to_csv(
        out / "audit_clusters.csv", index=False)

    n_cl, n_fl = len(cl_flag), int(cl_flag.sum())
    lines = [f"Strict rules: brand (first word shared with <= {args.max_brand_keys} training keys) or close (ratio >= {args.close:g})",
             f"Flagged OOD clusters: {n_fl} of {n_cl} ({100 * n_fl / n_cl:.1f}%)",
             f"Flagged OOD rows:     {int(flag_row.sum())} of {len(y)} ({100 * flag_row.mean():.1f}%)"]
    for name, col in (("brand rule only", "flag_brand"), ("close rule only", "flag_close")):
        f = pd.Series(clusters).map(
            cl.assign(f=cl.key.map(kd[col])).groupby("cluster")["f"].any())
        lines.append(f"  {name}: {100 * f.mean():.1f}% of OOD rows")
    for th in (60, 70, 80):  # loose similarity, for information only
        f = pd.Series(clusters).map(cl.assign(f=cl.key.map(
            kd.ratio) >= th).groupby("cluster")["f"].any())
        lines.append(
            f"  (loose, not used) ratio >= {th}: {100 * f.mean():.1f}% of OOD rows")
    print("\n".join(lines))

    # ---- F1 on all / far / flagged ----
    far = ~flag_row  # 'clean' rows

    def f1(p, mask):
        return macro_f1(y[mask], p.argmax(1)[mask]) if mask.sum() > 0 else np.nan

    runs = {}
    for m in MODELS:
        if (PROB_DIR / f"{m}_ood.npy").exists():
            runs[m if m not in ("distilbert_finetuned", "minilm_finetuned")
                 else f"{m} (reported)"] = load_probs(m, "ood")
    for pf in sorted((OUT_DIR / "probs").glob("*_seed*_ood.npy")):
        if pf.name.startswith(("distilbert", "minilm")):
            runs[pf.stem.replace("_ood", "").replace(
                "_seed", " seed ")] = np.load(pf).astype(np.float64)
    table = pd.DataFrame([{"run": n, "f1_all": f1(p, np.ones(len(y), bool)), "f1_clean": f1(p, far),
                           "f1_flagged": f1(p, flag_row)} for n, p in runs.items()])
    table["change_clean_vs_all"] = table.f1_clean - table.f1_all
    table.round(4).to_csv(out / "audit_f1.csv", index=False)
    pd.set_option("display.width", 200)
    print("\n" + table.round(4).to_string(index=False))

    # ---- control: random subsets of clusters of the same size as the clean set ----
    rngc = np.random.default_rng(args.seed + 1)
    all_cl = pd.unique(np.asarray(clusters))
    n_keep = int(pd.unique(np.asarray(clusters)[far]).size)
    cl_np = np.asarray(clusters)
    ctrl = {n: []
            for n in ("logistic_regression", "distilbert_finetuned (reported)")}
    pc = {n: runs[n].argmax(1) for n in ctrl}
    for _ in range(args.n_control):
        keep = np.isin(cl_np, rngc.choice(all_cl, size=n_keep, replace=False))
        for n in ctrl:
            ctrl[n].append(macro_f1(y[keep], pc[n][keep]))
    lines += ["",
              f"Control: {args.n_control} random subsets of {n_keep} OOD clusters (same count as the clean set)"]
    for n, v in ctrl.items():
        obs = table.set_index("run").loc[n, "f1_clean"]
        lines.append(f"  {n:34s} random subsets: mean {np.mean(v):.4f}, 2.5-97.5% {np.percentile(v, 2.5):.4f}-{np.percentile(v, 97.5):.4f};"
                     f" clean set: {obs:.4f}")
    print("\n".join(lines[-3:]))

    # ---- paired DistilBERT - LR on clean rows, cluster bootstrap ----
    rng = np.random.default_rng(args.seed)
    lr = runs["logistic_regression"].argmax(1)
    cl_arr = np.asarray(clusters)
    uniq = pd.unique(cl_arr[far])
    idx_by = {c: np.flatnonzero((cl_arr == c)) for c in uniq}
    boot = {n: [] for n in runs if n.startswith("distilbert")}
    preds = {n: runs[n].argmax(1) for n in boot}
    for _ in range(args.n_boot):
        ids = np.concatenate(
            [idx_by[c] for c in rng.choice(uniq, size=len(uniq), replace=True)])
        f_lr = macro_f1(y[ids], lr[ids])
        for n in boot:
            boot[n].append(macro_f1(y[ids], preds[n][ids]) - f_lr)
    lines += ["", f"DistilBERT minus Logistic Regression, macro F1 on clean rows ({int(far.sum())} rows), "
              f"{args.n_boot} cluster-bootstrap resamples:"]
    for n, v in boot.items():
        pt = f1(runs[n], far) - f1(runs["logistic_regression"], far)
        lo, hi = np.percentile(v, [2.5, 97.5])
        lines.append(
            f"  {n:34s} {100 * pt:+.1f} pts  (95% CI {100 * lo:+.1f} to {100 * hi:+.1f})")
    print("\n".join(lines[-(len(boot) + 2):]))

    # ---- closest flagged pairs for manual spot checks ----
    top = det[det.flag_cluster].sort_values(
        ["rows", "ratio"], ascending=False).head(40)
    print("\nLargest flagged OOD / training key pairs (check by eye whether they are the same merchant):")
    for _, r in top.iterrows():
        why = f"brand {r.brand_token}" if r.flag_brand else "close"
        print(
            f"  {r.key!r:30} ~ {r.nearest_ratio!r:30} ratio {r.ratio:5.1f} | {why:18s} | rows {r.rows}")
    (out / "audit_summary.txt").write_text("\n".join(lines) + "\n")
    print(
        f"\nSaved audit_clusters.csv, audit_f1.csv, audit_summary.txt to {out}/")


if __name__ == "__main__":
    main()
