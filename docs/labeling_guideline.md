# Category Labeling Guideline (v0.2)

**Purpose:** This document operationalizes the 13-category taxonomy (11 spending categories plus Income and Other) so that labeling stays consistent across data sources, across time, and across whoever does the annotation, including the OOD/multilingual slice. Every ambiguous transaction should be resolvable by checking this document. The version number changes whenever a rule changes, and each change is noted in the changelog at the bottom; this is part of the dataset documentation.
**Purpose:** This document operationalizes the 13-category taxonomy (11 spending categories plus Income and Other) so that labeling stays consistent across data sources, across time, and across whoever does the annotation, including the OOD/multilingual slice. Every ambiguous transaction should be resolvable by checking this document. The version number changes whenever a rule changes, and each change is noted in the changelog at the bottom; this is part of the dataset documentation.

---

## 1. Category Definitions

For each category: **scope**, **includes**, **excludes**, and four example transaction strings. The examples are real strings from the two training sources, shown exactly as they appear in the data (US bank rows carry a `[debit]`/`[credit]` tag; Mitul Shah rows do not).

### Groceries
- **Scope:** Food and household staples bought for home consumption.
- **Includes:** Supermarkets, discounters, butchers, bakeries, farmers markets.
- **Excludes:** Prepared/ready-to-eat food meant for immediate consumption (→ Restaurants).
- **Examples:** `[debit] PUBLIX - INDIANAPOLIS`, `[debit] FOOD4LESS CHI #0559`, `[debit] 99ranch Cha #43046`, `[debit] FOODMAXX #93577 MINNEAPO`

### Restaurants
- **Scope:** Prepared food and drink, eaten in or taken away.
- **Includes:** Restaurants, cafés, bars, fast food, food delivery platforms.
- **Excludes:** Groceries bought to cook at home; alcohol bought at a supermarket (→ Groceries).
- **Examples:** `[debit] SQ *CHILI'S`, `[debit] TST* arby's`, `[debit] JOLLIBEE #53419 QUEENS`, `Quiznos Store Strip Mall`

### Entertainment
- **Scope:** Leisure and media consumption, not travel-related.
- **Includes:** Streaming subscriptions, cinema, concerts, games, gyms/hobby memberships.
- **Excludes:** Sit-down dining as part of an outing (→ Restaurants unless it's a bundled ticket, e.g. cinema+snack combo → Entertainment).
- **Examples:** `Netflix - AUSTRALIA`, `Cinemark (Card)`, `Gym Branch Mall`, `[debit] GOOGLE *CRUNCHYROLL`

### Transportation
- **Scope:** Routine local/regional movement.
- **Includes:** Public transit, ride-hailing, fuel, parking, car maintenance, tolls.
- **Excludes:** Flights, hotels, long-distance/holiday travel (→ Travel).
- **Examples:** `[debit] FASTRAK TOLLS`, `Chevron - Rush Hour`, `Metro #8751 - INDIA`, `Zipcar Center - Weekday`

### Shopping
- **Scope:** Non-food retail goods, general merchandise.
- **Includes:** Clothing, electronics, home goods, online marketplaces (when the item isn't identifiable as another category).
- **Excludes:** Groceries; anything clearly medical (→ Healthcare).
- **Examples:** `[debit] MARSHALLS*G8UA3K0UVU`, `[debit] PYPL*MICRO CENTER`, `[debit] Buffalo Exchange #4581 Phoenix`, `Target #4675 Store TXN663104`

### Utilities
- **Scope:** Recurring home-operating running costs (services consumed, not the cost of the home itself).
- **Includes:** Electricity, gas, water, internet, mobile phone plans, waste collection fees.
- **Excludes:** Rent or mortgage payments (→ Housing).
- **Examples:** `[debit] PG&E CABLE SVC WEB ID: 6XUWMW5E`, `[debit] Withdrawal from AT&T WEB ONLINE`, `Broadband #4216`, `HughesNet - AUSTRALIA`

### Housing
- **Scope:** Cost of occupying a home.
- **Includes:** Rent payments, mortgage payments, property management fees, HOA-style fees.
- **Excludes:** Utilities consumed inside the home (→ Utilities); one-off home-goods purchases (→ Shopping).
- **Examples:** `[debit] MAA MONTHLY RENT`, `[debit] INVITATION HOMES RENT`, `[debit] NATIONSTAR HOME LOAN`, `[debit] NEWREZ PAYMENT`

### Insurance
- **Scope:** Insurance premium payments.
- **Includes:** Health, liability, car, home, life insurance premiums.
- **Excludes:** Actual medical treatment costs (→ Healthcare).
- **Examples:** `[debit] ALLSTATE HOME PREMIUM`, `[debit] USAA PREMIUM PPD ID: 9060079731`, `[debit] AFLAC PAYMENT`, `[debit] HARTFORD PAYMENT`

### Healthcare
- **Scope:** Direct medical spending.
- **Includes:** Pharmacies, doctor co-pays, dental, optical.
- **Excludes:** Insurance premiums (→ Insurance); wellness/gym (→ Entertainment).
- **Examples:** `[debit] PP*Cleveland Clinic`, `[debit] MDLIVE VIRTUAL VISIT`, `[debit] Dr Lee Pediatrics`, `Cardiologist TXN143192`

### Education
- **Scope:** Learning-related spending.
- **Includes:** Tuition, course platforms, books for study, exam fees.
- **Excludes:** General bookstore purchases with no clear study purpose (→ Shopping, use judgment).
- **Examples:** `[debit] COURSERA*249J0ISQC`, `[debit] PLURALSIGHT*F7B59A70TTHB`, `[debit] SKILLSHARE*0XLGCACDATN`, `[debit] PAYPAL *UDEMY IYT7YN9S2E`

### Travel
- **Scope:** Long-distance and holiday-related spending.
- **Includes:** Flights, hotels, holiday booking platforms, travel insurance for a trip, car rental abroad.
- **Excludes:** Daily local commuting (→ Transportation).
- **Examples:** `[debit] SPIRIT AIRLINES`, `[debit] DOUBLETREE #6972 INDIANAPOLIS`, `[debit] VRBO; PURCHASE`, `[debit] PAYPAL *Msc Cruises`

### Income
- **Scope:** Money received, not spent. Kept separate from the 11 spending categories so downstream analytics don't conflate "how much came in" with "how it was spent."
- **Includes:** Salary/wage deposits, government direct deposits, benefits, dividends, seller payouts. Refunds are not Income: they keep the original category (see Section 3, Handling Special Cases).
- **Excludes:** Nothing spending-related belongs here at all.
- **Examples:** `Salary - USA TXN456120`, `Dividend #7739 Center`, `Sick Pay #8704`, `[credit] etsy seller payment`

### Other
- **Scope:** True catch-all — use sparingly and only when no category fits after checking this whole guideline.
- **Includes:** Bank fees, ATM/account fees, cash withdrawals, transfers between own accounts, unidentifiable merchant codes.
- **Excludes:** Nothing that can be reasonably assigned elsewhere — "Other" should never exceed a small fraction of the dataset; if it does, that's a sign the taxonomy needs a category added.
- **Examples:** `[debit] NON-NETWORK ATM FEE`, `[debit] ALLPOINT ATM WITHDRAWAL`, `[debit] ACCOUNT CLOSURE FEE - 99/17`, `[credit] REMOTE DEPOSIT`

---

## 2. Confusable Pairs — Explicit Tie-Break Rules

| Pair | Rule |
|---|---|
| Restaurants vs. Groceries | If the merchant primarily sells food to be consumed *on the spot or immediately after purchase*, it's Restaurants. If it sells ingredients/products, it's Groceries. Supermarket bakeries selling a single coffee-to-go: still Groceries unless it's a standalone café brand. |
| Shopping vs. Entertainment | If the purchase is a physical/digital *good* (electronics, clothes), Shopping. If it's an *experience or access* (subscription, ticket, session), Entertainment. |
| Insurance vs. Healthcare | Recurring premium = Insurance. One-off treatment/prescription = Healthcare. |
| Transportation vs. Travel | Local/regional and recurring = Transportation. Long-distance, holiday, or booking-platform-mediated = Travel. |
| Utilities vs. Other | If it's a recognizable recurring home-operating cost, Utilities. If it's a bank/account mechanic (fee, transfer, withdrawal), Other. |
| Housing vs. Utilities | Payment secures the home itself (rent/mortgage) = Housing. Payment is for a service consumed inside it (power, water, internet) = Utilities. |
| Income vs. Other | Money coming in as earnings (salary, government deposits, benefits, dividends, seller payouts) = Income; a refund keeps its original category (Section 3). Money out for bank mechanics (fees, withdrawals, transfers), and a deposit with no identifiable source (e.g., a remote deposit), = Other. |

---

## 3. Handling Special Cases

- **Refunds/reversals:** Label with the *original* category the refund corresponds to, not "Other" — note the transaction as a refund in a separate boolean column if the dataset schema supports it.
- **Recurring subscriptions with ambiguous merchant names** (e.g., generic payment processor strings like `PAYPAL *XYZ123`): if the underlying merchant can't be identified from the string alone, label as Other and flag for exclusion from clean training examples, since this exact ambiguity is realistic noise that should be represented but should not force a falsely confident label.
- **Multi-item transactions:** Label by the *dominant* purchase type where identifiable; otherwise Other.
- **Confidence flag:** For borderline calls, add a `label_confidence: low/medium/high` field. This allows a later filter for a "clean" high-confidence training subset versus the full noisy set, and gives material for the error analysis.

---

## 4. Annotation Process Notes

- Labeling is done in batches of about 50–100 transactions, and the guideline is re-read before each batch to avoid rule drift over a long session.
- The self-labeled OOD/German slice follows exactly the same rules; its smaller size does not justify looser rules.
- If a new pattern appears that is not covered here, it is added to this document with an example before labeling continues, so that every labeling decision stays documented.

---

## Changelog
- v0.1 — Initial version, 11 categories, core tie-break rules established.
- v0.2 — Added Housing and Income categories after inspecting real data from both training sources (US Bank v2, Mitulshah). Taxonomy is now 13 categories: Groceries, Restaurants, Entertainment, Transportation, Shopping, Utilities, Housing, Insurance, Healthcare, Education, Travel, Income, Other. Resolved the earlier open question on rent handling.
