# A Study of Classical and Transformer-based NLP Models for Personal Finance Transaction Categorization

**Individual Project — M.Eng. Information Technology**
Frankfurt University of Applied Sciences 

Student: Avradip Mazumdar | Supervisor: Prof. Dr. Andreas Pech 

**Final project report:** [docs/Project_Report.pdf](docs/Project_Report.pdf)

---

## Table of Contents

- [Project Context](#project-context)
- [Research Question and Hypotheses](#research-question-and-hypotheses)
- [Dataset](#dataset)
- [Experimental Design](#experimental-design)
- [Models](#models)
- [Results — Accuracy](#results--accuracy)
- [Results — Confidence Calibration](#results--confidence-calibration)
- [Results — Data Efficiency](#results--data-efficiency)
- [Results — Inference Cost](#results--inference-cost)
- [Results — Merchant-Cluster Audit of the OOD Split](#results--merchant-cluster-audit-of-the-ood-split)
- [Results — Robustness Across Training Seeds](#results--robustness-across-training-seeds)
- [Results — Training-Configuration Check (DistilBERT)](#results--training-configuration-check-distilbert)
- [Results — Confidence, Temperature Scaling and a Cascade](#results--confidence-temperature-scaling-and-a-cascade)
- [Error Analysis](#error-analysis)
- [Hypothesis Assessment](#hypothesis-assessment)
- [Demonstrator](#demonstrator)
- [Codebase Structure](#codebase-structure)
- [How to Run](#how-to-run)
- [Key Engineering Decisions](#key-engineering-decisions)
- [Limitations](#limitations)
- [Future Work](#future-work)
- [AI-Use Disclosure](#ai-use-disclosure)
- [References and License](#references-and-license)

---

<a id="project-context"></a>
## Project Context

The Project asks a practical question from personal-finance apps: **can a model read a noisy bank-transaction
description such as `[debit] STARBUCKS #1234` or `PYPL*BRILLIANT.ORG` and put it into the right spending
category** — and does a transformer do this better than classical machine learning, especially for merchants it
has never seen?

The study compares **eight models** on a **13-category** task, on two test sets:

| Test set | Size | What it measures |
|---|---|---|
| In-distribution test | 11,996 rows | Merchants also seen in training |
| **Out-of-distribution (OOD)** | 16,031 rows | **1,541 merchant clusters held out entirely** — the realistic "new merchant" case (clustered by merchant key; the audit below shows that some same-brand overlap remains) |

Besides accuracy, it covers repeated training runs, confidence calibration and selective prediction, temperature
scaling, a Logistic-Regression-first cascade, data efficiency, inference cost, a structured error analysis and a
small FastAPI demonstrator. The experimental design, findings, limitations and reproducibility details are documented in the
[final project report](docs/Project_Report.pdf) and the accompanying source code.

---

<a id="research-question-and-hypotheses"></a>
## Research Question and Hypotheses

> Do transformer models categorize noisy transaction descriptions better than classical ML models, with the
> largest gains on unseen merchants and low-resource categories?

The hypothesis has four parts, each tested separately below: **H1** higher accuracy on unseen merchants,
**H2** better calibrated confidence, **H3** better data efficiency, **H4** larger gains on low-resource categories.

---

<a id="dataset"></a>
## Dataset

Two public Hugging Face datasets (both MIT) were remapped to 13 categories (Groceries, Restaurants,
Entertainment, Transportation, Shopping, Utilities, Housing, Insurance, Healthcare, Education, Travel, Income,
Other), subsampled to 4,000 rows per source and raw category, and merged to **96,000 rows**.
An initial set of 11 categories was extended by Housing and Income after inspecting the raw labels.

| Source | Rows used | Nature | License |
|---|---|---|---|
| [DoDataThings/us-bank-transaction-categories-v2](https://huggingface.co/datasets/DoDataThings/us-bank-transaction-categories-v2) | 68,000 | Synthetic transaction descriptions | MIT (tagged *Synthetic*) |
| [mitulshah/transaction-categorization](https://huggingface.co/datasets/mitulshah/transaction-categorization) | 28,000 (of ~4.5 M) | Sampled from a much larger dataset | MIT — cite Mitul Shah (2025) |
| **Total** | **96,000** | Merged and remapped to 13 categories | |

<p align="center"><img src="docs/figures/fig02_dataset.png" width="560" alt="Dataset composition by category and source"></p>

*Rows per category and source. Housing, Other, Insurance, Groceries, Education and Travel come from one source
only.* Raw data is **not** redistributed; see [How to Run](#how-to-run).

**The final classes are not balanced.** The balancing (4,000 rows per source and raw category) was applied *before*
remapping, and several raw categories map to the same final category. The final class sizes are therefore unequal:
Entertainment and Shopping have 12,000 rows each, seven categories have 8,000 and four (Insurance, Groceries,
Education, Travel) have 4,000. This is why macro F1, which weights all 13 categories equally, is the headline metric.

---

<a id="experimental-design"></a>
## Experimental Design

<p align="center"><img src="docs/figures/fig01_pipeline.png" width="460" alt="Pipeline from raw data to demo"></p>

**The OOD split is the core of the design.** Transactions are clustered by normalized merchant key
(payment-processor prefixes such as `PYPL*` or `VENMO PAYMENT TO` are stripped first, then near-duplicates are
merged with `rapidfuzz`). 15% of merchant clusters are removed from training, validation and in-distribution test
and kept as the OOD set. Splits (seed 42): train 55,978 · validation 11,995 · test 11,996 · OOD 16,031.

Both test sets are scored with **accuracy, macro precision / recall / F1 and per-category F1**. Macro F1 on the
OOD set is the headline metric. Uncertainty uses a **merchant-clustered bootstrap**, because rows of one
merchant are not independent.

---

<a id="models"></a>
## Models

| Group | Model | Input |
|---|---|---|
| Classical (v2) | Logistic Regression, Linear SVM, Naive Bayes, Random Forest, XGBoost | TF-IDF word 1–2-grams + char 2–5-grams (digits collapsed) + 19 hand-made features = 38,914 features |
| Transformer 1 | Frozen `paraphrase-multilingual-MiniLM-L12-v2` + Logistic Regression | 384-d sentence embedding |
| Transformer 2 | **Fine-tuned `distilbert-base-uncased`** | raw text, max 32 tokens |
| Transformer 3 | Fine-tuned multilingual MiniLM (same base as Transformer 1) | raw text, max 32 tokens |

All five classical models share one feature pipeline and **one tuning protocol** (8 candidates, 40% training
subset, validation macro F1). The fine-tuned transformers use one fixed recipe (class-weighted cross-entropy,
6 epochs with early stopping, batch 16, default learning rate 5e-5, seed 42; T4 GPU on Google Colab) and were
**not** hyperparameter-tuned, so the comparison is, if anything, conservative towards the transformers. Four further
seeds for DistilBERT and three for MiniLM were trained later (see [robustness](#results--robustness-across-training-seeds)).
An untuned v1 classical set (word n-grams only) is kept as a reference.

---

<a id="results--accuracy"></a>
## Results — Accuracy

OOD macro F1 on unseen merchants (higher is better). Open circles show the in-distribution score of the same model.
**The table and figure show the reported run (seed 42); for the two fine-tuned transformers this is one draw of several,
and for DistilBERT it is the best of five (see [robustness](#results--robustness-across-training-seeds)).**

<p align="center"><img src="docs/figures/fig03_id_vs_ood.png" width="560" alt="In-distribution vs OOD macro F1"></p>

| Model | In-dist. macro F1 | **OOD macro F1** | OOD accuracy | Drop |
|---|---|---|---|---|
| **Fine-tuned DistilBERT** | 0.9957 | **0.9329** | 0.917 | 0.063 |
| Logistic Regression (v2) | 0.9957 | 0.8811 | 0.854 | 0.115 |
| Fine-tuned MiniLM | 0.9942 | 0.8767 | 0.855 | 0.118 |
| Linear SVM (v2)* | 0.9953 | 0.8543 | 0.833 | 0.141 |
| Naive Bayes (v2) | 0.9825 | 0.8365 | 0.815 | 0.146 |
| XGBoost (v2) | 0.9936 | 0.8191 | 0.780 | 0.175 |
| Random Forest (v2) | 0.9547 | 0.7450 | 0.728 | 0.210 |
| Frozen MiniLM + LogReg | 0.8626 | 0.6623 | 0.670 | 0.200 |

\* Platt-calibrated predictions; the raw SVM scores 0.8514 OOD. All numbers regenerate with
`src/eval/results_table.py` (`reports/results/`).

**What the numbers say**

- The in-distribution test set cannot separate the five best models (0.994–0.996); **the comparison is decided on
  unseen merchants**.
- Fine-tuned DistilBERT beats the best tuned classical model by **5.2 points in the reported run (2.6 points on
  average over five runs)** — against 9.6 points when compared with the untuned v1 baselines. Fair baselines matter.
- The advantage comes from **fine-tuning, not from "being a transformer"**: the same MiniLM scores 0.662 frozen and
  0.877 fine-tuned, which only matches Logistic Regression.

**How certain is that?** Resampling merchants (not rows) gives intervals 7–13× wider than row-level ones (these
intervals describe the reported run and do not include run-to-run training variance):

<p align="center"><img src="docs/figures/fig04_bootstrap_ci.png" width="560" alt="Merchant-clustered bootstrap intervals"></p>

DistilBERT − Logistic Regression = **+5.2 points (95% CI +2.2 to +8.6)** in the reported run. Fine-tuned MiniLM vs
Logistic Regression (−0.4, CI −3.4 to +2.9) is a tie, and the ordering among the classical models is *not*
established.

**Is the lead driven by a few large clusters?** No. Removing the 1, 3 or 5 largest OOD clusters (rows removed,
models not retrained) leaves DistilBERT (reported run) ahead of the best classical model by 5.2, 5.4, 5.5 and 5.5 points, whereas
the order among the classical models changes (the 951-row `PREAUTHORIZED WITHDRAWAL` cluster alone moves the Linear SVM
and XGBoost up by about 3 points).

<p align="center"><img src="docs/figures/fig14_cluster_removal.png" width="520" alt="OOD macro F1 after removing the largest clusters"></p>

**Per-category OOD F1** — DistilBERT is best or tied in 9 of 13 categories; its weak spots are Income, Other,
Transportation and Shopping.

<p align="center"><img src="docs/figures/fig05_per_category_f1.png" width="430" alt="Per-category OOD F1 heatmap"></p>

**Confusion matrices** (OOD, row-normalized: each row shows where the transactions of one true category go).
The two largest off-diagonal cells for DistilBERT are Income → Other (491) and Shopping → Transportation (313),
together about 60% of its errors. The matrices of all eight models are produced by
`src/eval/confusion_matrices_all_models.py`.

<p align="center"><img src="docs/figures/fig20_confusion_ood.png" width="700" alt="Confusion matrices for DistilBERT and Logistic Regression on unseen merchants"></p>

---

<a id="results--confidence-calibration"></a>
## Results — Confidence Calibration

Expected Calibration Error (ECE, 10 bins) on unseen merchants, and how often a *wrong* prediction is made with more
than 90% confidence.

<p align="center"><img src="docs/figures/fig08_calibration.png" width="560" alt="ECE and overconfident errors"></p>

The transformers win on accuracy but **not on calibration**. In the reported run, 98% of DistilBERT's OOD predictions
fall in the 0.9–1.0 confidence bin, and **91% of its wrong predictions are made at over 90% confidence** (MiniLM 89%,
Logistic Regression 24%, XGBoost 13%). For that run a "send low-confidence predictions to review" rule would catch
few of the transformer's mistakes; the next sections show that this differs between training runs and that
temperature scaling fitted on held-out merchants repairs much of the overconfidence. Logistic Regression is the best-calibrated accurate model (ECE 0.038). The Linear SVM
is the only model with an explicit calibration step (Platt scaling fitted on validation).

The **reliability diagram** shows the same thing per confidence bin: Logistic Regression stays close to the diagonal,
whereas DistilBERT and MiniLM put almost all predictions into the last bin, where DistilBERT states 0.999 and
delivers 0.923 (MiniLM: 0.998 stated, 0.866 delivered). In-distribution both are almost perfectly calibrated, so the
overconfidence appears only under the merchant shift.

<p align="center"><img src="docs/figures/fig09_reliability_ood.png" width="460" alt="Reliability diagram on unseen merchants"></p>

---

<a id="results--data-efficiency"></a>
## Results — Data Efficiency

Every model was retrained on 5, 10, 25, 50 and 100% of the training set.

<p align="center"><img src="docs/figures/fig10_learning_curves.png" width="560" alt="Learning curves"></p>

- DistilBERT with **5% of the data (2,798 rows)** scores 0.848 — Logistic Regression needs about five times as
  much data to match it.
- DistilBERT with 25% of the data (0.8995) is above every classical model trained on 100% (best 0.8811), but the
  1.8-point margin is about one run-to-run standard deviation, so read it as roughly on par.
- The dip at 50% looks like run-to-run variance of fine-tuning (single seed), not a real effect (standard deviation
  over five full-data runs: 1.8 points).
- The 100% point of DistilBERT (0.9329) is the best of its five full-data runs (mean 0.9072), whereas the 5–50% points are single runs, so the curve shows a clear advantage at small sizes, not a precise trend.
- Low-resource *categories* are only weakly supported: small categories score about 5 points lower at 5% data for
  7 of 8 models, but the gap reverses with full data. What is held out matters more than category size.

---

<a id="results--inference-cost"></a>
## Results — Inference Cost

Full pipeline (featurization / tokenization included), CPU, batch size 1, 300 OOD transactions.

<p align="center"><img src="docs/figures/fig11_cost_quality.png" width="520" alt="Cost versus quality"></p>

| Model | Median latency | Size on disk | Peak RAM | OOD macro F1 |
|---|---|---|---|---|
| Logistic Regression v2 | **3.05 ms** | 4.1 MB | 153 MB | 0.8811 |
| Fine-tuned DistilBERT | 62.1 ms | 268 MB | 933 MB | **0.9329** |
| Fine-tuned MiniLM | 32.6 ms | 471 MB | 1,061 MB | 0.8767 |
| Random Forest v2 | 92.6 ms | 515 MB | 529 MB | 0.7450 |

Only **Logistic Regression and fine-tuned DistilBERT** lie on the cost–quality frontier: +2.6 points of OOD macro F1
on average (+5.2 in the reported run) costs about 20× the latency. Parameter counts are not comparable across families (weights vs. coefficients vs. tree
nodes); the full table is in `reports/inference_cost/inference_cost.csv`. One machine, one run. Latency is the median of 300 single transactions (batch 1); batched throughput (2,048 transactions, batches of 256) is a separate measurement: Logistic Regression reaches about 6,900 transactions per second in batches (0.14 ms each), against about 330 per second one call at a time (3.05 ms).

---

<a id="results--merchant-cluster-audit-of-the-ood-split"></a>
## Results — Merchant-Cluster Audit of the OOD Split

The merchant key is the first two normalized tokens, and keys are merged when their similarity is at least 85. Spellings
or suffixes of one brand (for example NETFLIX and NETFLIX ACH, or VERIZON and VERIZON ELM) can therefore become
different clusters, and one of them can land in training while the other is held out. The audit
(`merchant_cluster_audit.py`, `merchant_audit_review.py`) compared every OOD cluster with the training keys and flagged
it when its first word (at least 4 letters, not a generic word) occurs in at most 30 training keys, or when a training
key is at least 85 similar. The 200 largest flagged clusters were reviewed by hand: does the nearest training merchant
belong to the same brand? After this review, 32 of the 200 labels were changed.

- **116 of the 200 reviewed clusters (3,563 rows, 22.2% of the OOD rows) are seen brands.** This is a lower bound: the remaining flagged clusters were not reviewed, and under the rule the share cannot exceed about 35%.
- Macro F1 on the OOD rows **with and without** these clusters:

| Model | All OOD | Without seen brands | Change (pts) |
|---|---|---|---|
| Logistic Regression | 0.8811 | 0.8614 | −2.0 |
| Linear SVM | 0.8543 | 0.8194 | −3.5 |
| Naive Bayes | 0.8365 | 0.7969 | −4.0 |
| XGBoost | 0.8191 | 0.7905 | −2.9 |
| Random Forest | 0.7450 | 0.7300 | −1.5 |
| Frozen MiniLM + LR | 0.6623 | 0.6403 | −2.2 |
| DistilBERT, reported run | 0.9329 | 0.9177 | −1.5 |
| DistilBERT, mean of 5 runs | 0.9072 | 0.8893 | −1.8 |
| MiniLM (ft), reported run | 0.8767 | 0.8570 | −2.0 |
| MiniLM (ft), mean of 4 runs | 0.8777 | 0.8589 | −1.9 |

Every model loses 1.3–4.0 points, so the headline scores are optimistic by about two points, but **the order of the
classical models is unchanged and DistilBERT stays ahead of Logistic Regression in all five runs** (+5.6 points, cluster-bootstrap 95% CI +2.0 to +9.8, in the reported run; +0.3 to +2.8 in the others; mean +2.8). MiniLM is tied with Logistic Regression (mean −0.2).
A stricter automatic check (333 clusters, 6,572 rows, 41% of OOD) gives scores 9–21 points lower, with DistilBERT's lead
between +5.6 and +13.6; it is a stress test, not a corrected OOD score (random subsets of the same size give about 0.89 for
Logistic Regression). The models were **not** retrained on a brand-level split.

So "unseen" here means unseen under the merchant key used for clustering. At least 22.2% of the OOD rows are confirmed same-brand, the split is not brand-disjoint, and the experiment supports generalization to merchants whose cluster key is not in training, with headline scores optimistic by about two points.

---

<a id="results--robustness-across-training-seeds"></a>
## Results — Robustness Across Training Seeds

DistilBERT was trained four more times (seeds 1–4) and fine-tuned MiniLM three more times (seeds 1–3) with the same
configuration. Logistic Regression is deterministic for given training data; the 40% subset that chooses C was repeated with five seeds (`lr_seed_check.py`): C = 10 (OOD F1 0.8811, seeds 42 and 1) or C = 30 (0.8781, seeds 2–4), a 0.3-point spread. The original scripts did not fix the seed
of the classification head, whereas the repeat script does, so the reported run is **not reproducible by its seed**
and is treated as one more draw (five DistilBERT runs, four MiniLM runs). GPU training is not bit-deterministic.

| Run | DistilBERT OOD F1 | vs. LogReg (pts) | MiniLM OOD F1 | vs. LogReg (pts) |
|---|---|---|---|---|
| 42 (reported) | 0.9329 | +5.2 | 0.8767 | −0.4 |
| 1 | 0.9120 | +3.1 | 0.8923 | +1.1 |
| 2 | 0.9020 | +2.1 | 0.8570 | −2.4 |
| 3 | 0.8822 | +0.1 | 0.8849 | +0.4 |
| 4 | 0.9067 | +2.6 | – | – |
| **Mean ± SD** | **0.9072 ± 0.0183** | **+2.6** | 0.8777 ± 0.0152 | −0.3 |

<p align="center"><img src="docs/figures/fig15_seed_stability.png" width="460" alt="OOD macro F1 of every training run"></p>

- **DistilBERT is ahead of Logistic Regression in all five runs and ranks first of eight in each**, but by 2.6 points
  on average (range +0.1 to +5.2); **the reported 5.2 points was the best of the five draws.**
- Fine-tuned MiniLM ties Logistic Regression (mean −0.3 points, range −2.4 to +1.1).
- In-distribution the runs are almost identical (macro F1 0.9957–0.9964), and so is the validation score
  (0.9960–0.9963), so validation on the same merchants cannot pick the best seed.
- Differences of one to two points between single transformer runs are within run-to-run noise.

---

<a id="results--training-configuration-check-distilbert"></a>
## Results — Training-Configuration Check (DistilBERT)

Both transformers use the library-default learning rate (5×10⁻⁵), no warm-up and no weight decay. To test whether the
result is an artefact of these untuned settings, DistilBERT was trained with four other learning rates (all with 10% warm-up
steps and weight decay 0.01), two seeds each (`train_transformer_sensitivity.py`, Colab T4, 21–24 minutes per run).

| Learning rate | Seed 1 | Seed 2 | Mean | vs. LogReg (pts) |
|---|---|---|---|---|
| 5×10⁻⁵ (default, no warm-up/decay) | 0.9120 | 0.9020 | 0.9070 | +2.6 |
| 2×10⁻⁵ | 0.9151 | 0.8977 | 0.9064 | +2.5 |
| 3×10⁻⁵ | 0.9035 | 0.9160 | 0.9098 | +2.9 |
| 5×10⁻⁵ | 0.8909 | 0.9110 | 0.9010 | +2.0 |
| 1×10⁻⁴ | 0.9030 | 0.8654 | 0.8842 | +0.3 |

OOD macro F1; Logistic Regression is 0.8811. In-distribution nothing separates the settings (validation 0.9956–0.9966), so
the validation set cannot choose among them. The eight runs score 0.865–0.916 (mean 0.900) against 0.882–0.933 (mean 0.907)
for the five default runs: **no setting is clearly better and none reaches the reported 0.9329**. Only 1×10⁻⁴ is worse (one run
0.8654, below Logistic Regression). Seven of eight runs are ahead of Logistic Regression (+1.0 to +3.5 points), so the finding
does not depend on the default configuration. Batch size, epoch ceiling, sequence length and scheduler were not varied, and two
seeds per setting cannot resolve differences below about two points. Raw results:
`reports/robustness/sensitivity/sensitivity_results_distilbert.csv`.

---

<a id="results--confidence-temperature-scaling-and-a-cascade"></a>
## Results — Confidence, Temperature Scaling and a Cascade

All three analyses use stored class probabilities of the OOD set and were repeated for every DistilBERT run
(Logistic Regression is identical in all of them). Temperature and threshold are fitted on one half of the OOD
merchant clusters and evaluated on the other half (20 random cluster-disjoint splits), so no row is used for choosing
and scoring at once. Values on half-sets are **not comparable** with the full-set values elsewhere in this README.

**Selective prediction** (answer only the most confident share, error rate among the answered):

<p align="center"><img src="docs/figures/fig16_selective_seeds.png" width="520" alt="Risk-coverage curves for every run"></p>

DistilBERT's confidence is **not a dependable rejection signal and depends on the run**: in seeds 1–3 the AURC
(0.027–0.035) beats Logistic Regression's (0.037) and 71–83% of the predictions can be answered at 5% error; in the
reported run and seed 4 the AURC is worse (0.062, 0.068) and only 18% and 25% can be answered at 5% error
(Logistic Regression: 55%). Over all runs DistilBERT's error rate at full coverage is 10.9% on average against 14.7%.

**Temperature scaling** (one scalar T on the logits, fitted by minimizing NLL; it never changes a prediction):

<p align="center"><img src="docs/figures/fig17_temperature_seeds.png" width="440" alt="ECE and NLL before and after temperature scaling"></p>

Fitted on held-out OOD merchants, T is about 3 for every DistilBERT run (2.6–3.2): the logits are about three times
too sharp. ECE falls in all five runs (0.080–0.112 to 0.056–0.081) and NLL falls by 48–60%, to below the unscaled
Logistic Regression (0.613). A temperature fitted in-distribution (1.35 for the reported run) leaves the OOD ECE
at 0.079, i.e. does almost nothing. Logistic Regression needs no scaling (T = 1.23 makes it slightly worse).

**Hybrid cascade** (exploratory; it shows the potential of the idea, not an optimized or production-ready configuration) — Logistic Regression first; DistilBERT only if the Logistic Regression confidence is below a
threshold, chosen on the calibration half as the smallest share sent on whose macro F1 stays within 1 point of
DistilBERT alone:

| Run | F1 DistilBERT | F1 cascade | Sent to DistilBERT | Gap recovered | ms/item |
|---|---|---|---|---|---|
| 42 (reported) | 0.947 | 0.938 | 15.7% | 81% | 12.8 |
| 1 | 0.927 | 0.917 | 10.0% | 66% | 9.2 |
| 2 | 0.921 | 0.906 | 6.1% | 36% | 6.8 |
| 3 | 0.902 | 0.902 | 5.0% | 94% | 6.2 |
| 4 | 0.921 | 0.913 | 7.1% | 69% | 7.5 |
| **Mean** | **0.924** | **0.915** | **8.8%** | **68% (pooled)** | **8.5** |

Logistic Regression alone: 0.897 (evaluation halves). Latency: 3.05 ms + share × 62.1 ms (median single-transaction CPU
latencies of the cost table; Logistic Regression always runs). Sending the same share at random gives 0.899, so the
Logistic Regression confidence does point to where DistilBERT helps. **Limits:** 38–78% of Logistic Regression's errors
are confident enough to bypass DistilBERT and cannot be corrected, and the share of the gap recovered varies between
36% and 94% across runs.

<p align="center"><img src="docs/figures/fig18_hybrid_frontier.png" width="460" alt="Cascade frontier for every run"></p>

*The frontier on all OOD rows is descriptive only (its best point is read from the same data it is measured on).*

---

<a id="error-analysis"></a>
## Error Analysis

**Errors arrive in whole-merchant blocks, not as scattered noise.** Five templates or merchants account for 803 of
DistilBERT's 1,332 OOD errors (60%).

<p align="center"><img src="docs/figures/fig12_error_concentration.png" width="520" alt="Error concentration"></p>

| Finding | Evidence |
|---|---|
| **Income → Other is one unseen template**, not label noise | All 490 errors are `[credit] Zelle payment from <NAME> <ID>`; the training set contains no Zelle row. An initial "inconsistent labels" explanation was tested and **retracted**. |
| **Income → Utilities** (classical models) | Maternity Leave, Paternity Leave and Social Security templates — also absent from training; DistilBERT gets 99–100% of them right |
| **Shopping → Transportation** | Four unseen merchants: UPS Store, Bloomingdale's, Von Maur, Family Dollar |
| **A wrapper phrase breaks classical models** | 951 rows of `PREAUTHORIZED WITHDRAWAL TO <merchant>`; deleting the phrase restores 0.94–0.98 accuracy (figure below) |
| **Guideline gap** | The labelling guideline has no rule for person-to-person payments (Zelle) |

<p align="center"><img src="docs/figures/fig13_wrapper_ablation.png" width="520" alt="Wrapper phrase counterfactual"></p>

Further analyses (details in Section IV-G of the report and in `reports/error_analysis/`, `reports/confusion_matrices/` and `reports/feature_importance/`): confusion matrices and per-class recall for all eight models, feature
importance for the five classical models, score decomposition (Linear SVM decides by class prior, Logistic
Regression by words), and occlusion saliency for the transformers (on wrong rows, the wrapper phrase overrides
the merchant). An informal 10-string German probe (4/10 correct for DistilBERT) is an exploratory observation only; a formal German
evaluation was not carried out (see [Future Work](#future-work)).

---

<a id="hypothesis-assessment"></a>
## Hypothesis Assessment

| Hypothesis | Verdict | Evidence |
|---|---|---|
| H1 — higher accuracy on unseen merchants | **Supported for fine-tuned DistilBERT only** | Ahead of Logistic Regression in 5 of 5 runs: +2.6 pts on average (range +0.1 to +5.2; reported run +5.2, CI +2.2 to +8.6); fine-tuned MiniLM ties Logistic Regression (−0.3); frozen embedding is worst. The transformers were not tuned, so these are not their maximum scores |
| H2 — better calibration | **Not supported** as trained; repairable | Neither transformer is better calibrated than LogReg. Reported runs, OOD ECE: DistilBERT 0.078, MiniLM 0.133, LogReg 0.038. Five DistilBERT runs: 0.080–0.112 vs. 0.058 (LogReg) on evaluation halves; MiniLM was analysed in its reported run only. Temperature scaling (DistilBERT only) fitted on held-out merchants cuts NLL by 48–60% |
| H3 — better data efficiency | **Supported** (fine-tuned transformers) | 5% data = 0.848 vs. 0.752 for the best classical model; 25% data roughly on par with the best classical at 100% |
| H4 — larger gains on low-resource categories | **Weakly supported** | ~5-point penalty at 5% data that vanishes with more data |

---

<a id="demonstrator"></a>
## Demonstrator

A FastAPI service with a one-page UI categorizes one transaction at a time with either fine-tuned DistilBERT or
Logistic Regression, shows the top-3 probabilities and a fixed note that confidence is not a reliable error signal.
The example buttons are chosen to show the findings above. The screenshot shows a correct case (both models label
a pre-authorized withdrawal to Airbnb as Travel); the Zelle and Family Dollar buttons show the failure cases.

<p align="center"><img src="docs/figures/fig19_demo.png" width="460" alt="Demo screenshots"></p>

```bash
uv run uvicorn src.demo.api:app --port 8000      # needs models/ in place (see "Trained model weights" under How to Run)
docker compose up --build                        # ~2 GB image, models mounted read-only
```

Open <http://localhost:8000>. Endpoints: `GET /health`, `GET /models`, `POST /predict`
(`text` 1–200 chars, `model` = `distilbert` | `logreg`, `direction` = `none` | `debit` | `credit`, `top_k` 1–5).
Models load lazily (`PRELOAD_MODELS=1` preloads them, as the Docker image does); `MODELS_DIR` sets the model folder.

---

<a id="codebase-structure"></a>
## Codebase Structure

```
Individual_Project/
├── src/
│   ├── data/        build_interim_dataset.py, split_dataset.py, inspect_merchant_clusters.py
│   ├── models/      classical_features.py, train_classical_v2.py, train_embedding_baseline.py,
│   │                train_distilbert_finetuned.py, train_minilm_finetuned.py, train_transformer_seeds.py (Colab), train_transformer_sensitivity.py (Colab),
│   │                predict_distilbert.py, classical_v2_ablation.py (feature ablation),
│   │                classical_v2_lr_check.py (Logistic Regression tuning vs. features),
│   │                (legacy v1: train_classical_baselines.py, train_logreg_baseline.py)
│   ├── eval/        results_table.py, calibration_all_models.py, confusion_matrices_all_models.py,
│   │                error_analysis_examples.py, ood_cluster_bootstrap.py, probe_cluster.py,
│   │                feature_importance*.py, wrapper_ablation*.py, transformer_saliency.py,
│   │                income_to_utilities.py, inference_cost_analysis.py, learning_curves.py,
│   │                learning_curve_transformer.py (Colab), german_probe.py,
│   │                robust_common.py, seed_stability.py, selective_prediction.py, temperature_scaling.py,
│   │                hybrid_cascade.py, seed_sweep_summary.py, make_report_figures.py, lr_seed_check.py (optional),
│   │                merchant_cluster_audit.py, merchant_audit_review.py,
│   │                calibration_analysis.py, confusion_matrix_analysis.py (earlier 3–4-model versions,
│   │                superseded by the *_all_models.py scripts)
│   └── demo/        api.py, static/index.html
├── tests/           pytest suite (features, API)
├── docs/            Project_Report.pdf, labeling_guideline.md, figures/
├── reports/         generated tables and figures (results, calibration, error analysis, ...);
│                    robustness/audit/ holds the audit tables and the reviewed labels;
│                    robustness/maxf1/ holds the cascade with the threshold that maximizes macro F1
│                    on the calibration half (about 31% sent to DistilBERT in the reported run),
│                    an alternative rule not used for the results quoted here
├── run_robustness.ps1 · run_seed_sweep.ps1   (Windows PowerShell drivers for the robustness analyses)
├── Dockerfile · docker-compose.yml · requirements-demo.txt
├── pyproject.toml · uv.lock
└── data/, models/   NOT in the repository (git-ignored)
```

The figures in `docs/figures/` are drawn from the tables in `reports/`, which the scripts above regenerate.

---

[//]: # (How to Run)

<a id="how-to-run"></a>
## How to Run

Python 3.12 and [uv](https://docs.astral.sh/uv/). Run from the repository root.

**1. Setup**

```bash
uv sync
```

This installs the project dependencies using `pyproject.toml` and the pinned versions in `uv.lock`.

**2. Data and Complete Project Archive**

**For the GitHub repository:** Raw data is not redistributed; both sources are public (MIT) and are downloaded from the Hugging Face pages linked under [Dataset](#dataset). Create `data/raw/` and save the two files there:

- US bank data: on the dataset page open *Files and versions* and download `transactions-synthetic.csv` (3.46 MB; the other two files are `README.md` and `.gitattributes`). Save it as `data/raw/us_bank_transactions.csv` (two columns: description with a `[debit]`/`[credit]` tag, and category).
- Mitul Shah data: the whole dataset is one file, `default/train/0000.parquet` (about 71 MB, 4.5 million rows, columns `transaction_description`, `category`, `country`, `currency`). Download it and save it as `data/raw/mitulshah_transaction_categorization.parquet`. No concatenation is needed.

**For the complete university submission archive:** The complete project folder, including the `data/` and `models/` directories, is provided separately as a split ZIP archive because the submission platform has a maximum file-size limit of 1 GB per file.

The archive consists of three volumes:

- `Project_Submission.zip.001`
- `Project_Submission.zip.002`
- `Project_Submission.zip.003`

All three volumes together form one complete ZIP archive. They must be downloaded and kept in the same directory before extraction.

**Extraction instructions (Windows):**

1. Download all three archive volumes and place them in the same directory.
2. Install [7-Zip](https://www.7-zip.org/) if it is not already installed.
3. Open `Project_Submission.zip.001` using 7-Zip.
4. Select **Extract** and choose a destination folder. Alternatively, open Windows Command Prompt in the directory containing the three archive volumes and run:

```cmd
"C:\Program Files\7-Zip\7z.exe" x Project_Submission.zip.001 -oProject_Extracted
```

5. Wait until extraction finishes. Do not extract the `.002` and `.003` files separately.

After extraction, navigate to the project root directory. Run the setup command from Step 1 (`uv sync`) before executing the scripts.

**Trained model weights.** The trained model weights are not included in the GitHub repository due to their size (DistilBERT 268 MB, fine-tuned MiniLM 471 MB, Random Forest 515 MB). They are included in the complete university submission archive described above. To reproduce the experiments from scratch, follow the training instructions in steps 3–6. The trained model files required to run the demonstrator are available in the university submission archive but are not publicly hosted.

**3. Reproduce the results**

| Step | Command | Where |
|---|---|---|
| 1. Remap and merge | `uv run python src/data/build_interim_dataset.py` | local |
| 2. Split + OOD holdout | `uv run python src/data/split_dataset.py` | local |
| 3. Classical models (v2) | `uv run python src/models/train_classical_v2.py` | local CPU; XGBoost on a Colab T4 GPU |
| 4. Frozen embedding + LogReg | `uv run python src/models/train_embedding_baseline.py` | local CPU (~16 min) |
| 5. Fine-tuned DistilBERT | `src/models/train_distilbert_finetuned.py` | **Colab T4** (~23 min) |
| 6. Fine-tuned MiniLM | `src/models/train_minilm_finetuned.py` | **Colab T4** (~28 min) |
| 7. Results table | `uv run python src/eval/results_table.py` | local |

Seeds: the split and the reported training runs use seed 42 (the reported transformer runs did not seed the classification head, so seed 42 of the repeat script does not reproduce them). Package versions are pinned in `uv.lock`; the base models are `distilbert-base-uncased` and `paraphrase-multilingual-MiniLM-L12-v2` from Hugging Face. Step 7 regenerates the results table shown above in `reports/results/`, so you can compare your numbers with it.

**Colab runs (GPU runtime).** In a Colab notebook, upload the four files `data/processed/{train,val,test_in_distribution,test_ood}.csv` into a folder `data/processed/`, upload the script you want to run next to it (for XGBoost, upload the whole `src/` folder), run `!pip install -q transformers accelerate` (plus `xgboost rapidfuzz` if missing), then:

| Run | Cell command | Download, then place in |
|---|---|---|
| DistilBERT (reported run) | `%run train_distilbert_finetuned.py` | `distilbert_finetuned.zip` (downloads itself) → unzip into `models/distilbert_finetuned/final/` |
| Fine-tuned MiniLM | `%run train_minilm_finetuned.py` | `minilm_finetuned.zip` (downloads itself) → unzip into `models/minilm_finetuned/final/` |
| XGBoost (tuned) | `!python src/models/train_classical_v2.py --models gradient_boosting --device cuda` | zip `models/classical_v2/gradient_boosting.joblib` and `reports/classical_v2/*.csv`, download, copy into the same local folders |
| Learning curve, DistilBERT | `!python learning_curve_transformer.py --data-dir data/processed --out-dir results --fractions 0.05,0.1,0.25,0.5` | `results/learning_curves_distilbert_finetuned.csv` and `results/per_category_distilbert_finetuned.csv` → `reports/learning_curves/` |
| Learning curve, MiniLM | `!python learning_curve_transformer.py --model-name sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 --tag minilm_finetuned --fractions 0.05,0.1,0.25,0.5 --data-dir data/processed --out-dir results` | the two `*_minilm_finetuned.csv` files → `reports/learning_curves/` |

The two fine-tuning scripts take no arguments (recipe and seed 42 are constants at the top). The default fractions of the learning-curve script are 0.1, 0.25 and 0.5, so `--fractions` adds the 5% point; the 100% points come from the original runs. Then run `uv run python src/eval/learning_curves.py --plot-only` locally. The seed runs and the configuration check use the commands of section 4 below.

Each calibration, probe and saliency script in `src/eval/` carries a usage line in its docstring.

**4. Robustness analyses (repeated seeds, selective prediction, temperature scaling, cascade)**

| Step | Command | Where |
|---|---|---|
| 1. Extra seeds, DistilBERT | `%run train_transformer_seeds.py --model distilbert --seeds 1 2 3 4` | **Colab T4** (~20–25 min per seed) |
| 2. Extra seeds, MiniLM | `%run train_transformer_seeds.py --model minilm --seeds 1 2 3` | **Colab T4** (~20–30 min per seed) |
| 3. Probability files | included: the extra seeds in `reports/robustness/probs/` (about 28 MB) and the reported runs of all eight models in `reports/calibration/probs/` (about 17 MB); only if you retrain, copy the new `<model>_seed<k>_{test,ood}.npy` / regenerate with `calibration_all_models.py` | local |
| 4. Seed stability, selective prediction, temperature scaling, cascade (reported run) | `.\run_robustness.ps1` | local CPU |
| 5. Same analyses for every extra seed + summary | `.\run_seed_sweep.ps1` | local CPU |
| 6. Multi-run figures for the report | `uv run python src/eval/make_report_figures.py` | local |

Use `%run` (not `!python`) in Colab so that the final zip download works. On Windows run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force` first. The analyses read the cached class probabilities of `calibration_all_models.py` (included in `reports/calibration/probs/`, so no models are needed); outputs go to `reports/robustness/`. `uv run python src/eval/lr_seed_check.py --seeds 42 1 2 3 4` tests whether the seed of the 40% tuning subset changes the Logistic Regression result (seed 42 must reproduce 0.8811; it does).

**Merchant-cluster audit (optional, uses the cached probabilities)**

```bash
uv run python src/eval/merchant_cluster_audit.py --close 85 --max-brand-keys 30 --n-control 200 --n-boot 500
uv run python src/eval/merchant_audit_review.py --export 200        # writes audit_review.csv to label by hand
uv run python src/eval/merchant_audit_review.py --labels reports/robustness/audit/audit_review_checked.csv
```

Outputs are in `reports/robustness/audit/` (`audit_clusters.csv`, `audit_f1.csv`, `audit_summary.txt`, `audit_reviewed_f1.csv`, `audit_reviewed_summary.txt`). The final run reports 116 same-brand (y) and 84 other (n) clusters.

**Training-configuration check (optional, Colab GPU, about 3 hours for 8 runs)**

```python
%run src/models/train_transformer_sensitivity.py --model distilbert --configs lr2e5_wu_wd lr3e5_wu_wd lr5e5_wu_wd lr1e4_wu_wd --seeds 1 2 --out-dir /content/sens
```

Needs `data/processed/{train,val,test_in_distribution,test_ood}.csv`. Unzip the downloaded results into `reports/robustness/sensitivity/`.

**Evaluation scripts and their outputs.** All are run from the repository root with `uv run python src/eval/<script>.py` (each docstring has the exact usage line). Rows marked *needs `models/`* load trained models (not in the GitHub repository, see "Trained model weights"); the others read only the data splits and the tracked cached probabilities.

| Script | Output (folder under `reports/` unless noted) |
|---|---|
| `results_table.py` | `results/`: summary, per-category and in-distribution/OOD tables (`results_tables.md`) |
| `calibration_all_models.py` | `calibration/`: ECE tables, reliability diagrams; writes the cached probabilities in `calibration/probs/` (*needs `models/`*) |
| `confusion_matrices_all_models.py` | `confusion_matrices/all_models/`: count tables, plots, per-class recall, most confused pairs |
| `ood_cluster_bootstrap.py` | `error_analysis/`: merchant-clustered bootstrap intervals and the removal of the largest clusters |
| `error_analysis_examples.py`, `income_to_utilities.py` | `error_analysis/`: example errors (Income → Other, Shopping → Transportation) and Income → Utilities |
| `feature_importance.py`, `feature_importance_nb_rf.py` | `feature_importance/`: top features and feature-group shares of the classical models (*needs `models/`*) |
| `wrapper_ablation.py`, `wrapper_ablation_transformers.py` | `feature_importance/`: effect of removing the wrapper phrase (classical models, transformers) (*needs `models/`*) |
| `transformer_saliency.py` | `error_analysis/`: occlusion saliency of the two fine-tuned transformers (*needs `models/`*) |
| `german_probe.py` | `german_probe/`: the informal German probe and its gibberish control (*needs `models/`*) |
| `inference_cost_analysis.py` | `inference_cost/`: latency, size, memory (*needs `models/`*) |
| `learning_curves.py` (+ `learning_curve_transformer.py` on Colab) | `learning_curves/`: learning-curve tables and plot; the classical part *needs `models/`* (it reads the tuned settings from the saved models in `models/classical_v2/`) |
| `seed_stability.py`, `selective_prediction.py`, `temperature_scaling.py`, `hybrid_cascade.py`, `seed_sweep_summary.py` | `robustness/`: seed stability, risk-coverage, temperature scaling, cascade, and the summary over all runs (`run_robustness.ps1`, `run_seed_sweep.ps1`) |
| `make_report_figures.py` | `robustness/`: the multi-run figures (selective prediction, cascade frontier, temperature) |
| `merchant_cluster_audit.py`, `merchant_audit_review.py` | `robustness/audit/`: audit tables, reviewed labels, scores with and without same-brand clusters |
| `lr_seed_check.py` | `robustness/`: Logistic Regression tuning-subset seed check |

The classical training scripts also write their own tables: `train_classical_v2.py` writes `classical_v2/` (results, tuning log, per-category scores), `classical_v2_ablation.py` the feature ablation and `classical_v2_lr_check.py` the Logistic Regression tuning-versus-features table. The figures in `docs/figures/` are drawn from the tables in `reports/`.

**5. Demo, tests, linting**

```bash
uv run uvicorn src.demo.api:app --port 8000
uv run pytest          # 34 tests: all pass with models/; without models/, 32 pass and 2 are skipped
uv run ruff check .
```

The API tests use a stub predictor; two integration tests run the real models and are skipped when `models/` is absent.

---

<a id="key-engineering-decisions"></a>
## Key Engineering Decisions

1. **Merchant-cluster OOD split instead of a random split.** A random split scores every model at ≈0.99 and hides
   the difference between them; holding out whole merchants measures the "new merchant" case.
2. **Processor-prefix stripping before clustering.** Without it, PayPal / Venmo / Cash App rows merge unrelated
   merchants into one cluster. The prefix list was built in three rounds of spot-checking and is not guaranteed
   exhaustive.
3. **One feature pipeline and one tuning protocol for all five classical models**, so differences come from the
   model and not from its preparation. Features and tuning together moved Logistic Regression from 0.798 to 0.881.
4. **Fine-tuned *and* frozen versions of the same MiniLM**, to separate "fine-tuning" from "architecture".
5. **Merchant-clustered bootstrap** instead of row-level intervals, because OOD rows come in merchant blocks.
6. **Platt scaling only for the SVM**, which has no probabilities; flagged as not like-for-like.
7. **Honest corrections documented in the report**: the "label noise" reading of Income → Other and the claim that Random
   Forest scatters Zelle rows were both retracted after checking (Section IV-G of the report).
8. **The demo shows its own limits**: the UI states that confidence is not an error signal.

---

<a id="limitations"></a>
## Limitations

- **Seed variance was measured only for the two fine-tuned transformers** (five and four runs; other models and the 5–50% learning-curve points are single runs). The reported DistilBERT run was the best of its five, the number of repeats is small, GPU runs are not bit-deterministic and the original run cannot be reproduced by its seed.
- **Temperature and cascade threshold are fitted on part of the OOD data** (20 random cluster splits of one OOD set; the repeats are not independent); a deployment would need a held-out-merchant validation set, and half-set values are not comparable with full-set values.
- **Classical models were tuned, transformers only checked**: four other learning-rate settings of DistilBERT (two seeds each) gave no gain (see the configuration check above), but batch size, epochs and scheduler were not varied; the validation set is in-distribution and saturated, so
  tuning cannot select for unseen-merchant generalization (an XGBoost run with default settings scored about
  2 points higher OOD than the tuned one).
- **No transaction amount**: neither source dataset has one (the US bank file has description and category only; the Mitul Shah file adds country and currency, which were not used). The models categorize from the text and the debit/credit tag alone; an amount could separate cases that look identical in text, such as a large recurring payment and a small one to the same merchant. The effect was not tested.
- **English-only, partly synthetic data**: absolute scores may not transfer to real bank statements. The final class
  sizes are unequal and artificial (see [Dataset](#dataset)). A formal German evaluation was not carried out; the
  informal probe shows a clear generalization gap.
- **The OOD split leaks some brands**: at least 22.2% of the OOD rows belong to brands that also occur in training (based on a manual review of the 200 largest flagged clusters only). The scores above were not recomputed on a corrected split, and the models were not retrained.
- Errors come in merchant blocks, so the OOD scores rest on far fewer independent observations than 16,031 rows.
- Saliency is word-level occlusion on selected examples, not a full attribution study.
- Cost measured on one machine; GPU inference not measured.

---

<a id="future-work"></a>
## Future Work

- A wider hyperparameter search for the transformers (with more seeds).
- A brand-level re-split of the data with all models retrained, so that no brand appears on both sides.
- A formal German and multilingual evaluation on a hand-labelled test set.
- A validation set that contains held-out merchants, to choose temperature and cascade threshold without using the test data, and uncertainty signals other than confidence, such as agreement between models.
- Data that includes the transaction amount (and date, currency), to compare a text-only model with a text-plus-amount model on the same merchant-held-out split.
- A rule for person-to-person payments in the labelling guideline, and evaluation on real, skewed account data.

---

<a id="ai-use-disclosure"></a>
## AI-Use Disclosure

AI tools were used as support tools in this project: for discussing how to structure the work, for help with writing and debugging parts of the code, for suggestions of possible analyses, for checking and reviewing data and labels, and for help with wording the documentation. The decisions on scope, datasets, models, evaluation protocol and the interpretation of results were made by the author, who also ran every experiment on a personal computer or on Google Colab, checked the results against the data, and corrected statements of the AI tools that turned out to be wrong. The audit procedure and the final labels and results are the author’s own responsibility. The author is responsible for all content of this report.

---

<a id="references-and-license"></a>
## References and License

**Data sources**
- Mitul Shah (2025). *Financial Transaction Categorization Dataset.* Hugging Face, [Link](https://huggingface.co/datasets/mitulshah/transaction-categorization).
- DoDataThings. *us-bank-transaction-categories-v2.* Hugging Face (synthetic, MIT). [Link](https://huggingface.co/datasets/DoDataThings/us-bank-transaction-categories-v2)

The scientific references are listed in the [final report](docs/Project_Report.pdf). License: see `LICENSE`.