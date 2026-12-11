# 🏦 Bank Marketing Campaign Response Prediction

[![Python](https://img.shields.io/badge/Python-3.13-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Classification-orange)](https://scikit-learn.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-9CCB3B)](https://xgboost.readthedocs.io/)
[![LightGBM](https://img.shields.io/badge/LightGBM-1D8F71)](https://lightgbm.readthedocs.io/)
[![CatBoost](https://img.shields.io/badge/CatBoost-6DB33F)](https://catboost.ai/)
[![Streamlit](https://img.shields.io/badge/Deployment-Streamlit-red?logo=streamlit&logoColor=white)](https://streamlit.io/)

This project predicts whether a customer is likely to respond to a bank marketing campaign using only information available before outreach begins. The workflow is intentionally designed around a leakage-safe, pre-campaign deployment strategy.

![Application Home](screenshots/01_home.png)

---

## Project status

The project currently uses a focused five-model benchmark:

- Logistic Regression
- Random Forest
- XGBoost
- LightGBM
- CatBoost

The benchmark uses 5-fold Stratified K-Fold cross-validation and evaluates the main classification metrics used in the project: precision, recall, F1-score, PR-AUC, and ROC-AUC.

The production model is the pre-campaign CatBoost classifier, which is saved and served in the Streamlit app.

---

## Why this project excludes duration

A critical leakage issue was identified in the original pipeline: the feature `duration` represents the length of the customer call in seconds. That information is only known after the call has already started, so including it in a pre-campaign targeting model artificially inflates performance.

To make this explicit, the pipeline evaluates two settings:

- Model A: post-contact features including `duration`
- Model B: pre-campaign features excluding `duration` and similar post-call variables

This makes the business distinction clear:

- Model A is a diagnostic upper bound
- Model B is the realistic deployment scenario

> The final app and saved model are built for pre-campaign targeting, not post-call evaluation.

---

## Repository workflow

The current workflow is:

Data → preprocessing → leakage-safe feature split → 5-model benchmark → model selection → final CatBoost deployment

The evaluation logic is handled in `baseline_model_evaluation.py` and the live app is served by `app.py`.

---

## Setup

Use Python 3.13 for this project.

```bash
python -m venv .venv
.\.venv\Scripts\activate
python -m pip install -r requirements.txt
```

Required packages include:

- pandas
- scikit-learn
- xgboost
- lightgbm
- catboost
- matplotlib
- streamlit
- joblib

---

## Dataset

The dataset is stored as `bank-full.csv` and follows the standard UCI bank marketing format.

Target column:

- `y` = customer response (`yes` / `no`)

---

## SQL analysis

Create a local SQLite database from the CSV with:

```bash
python sql/load.py
```

This creates `bank.db` in the repository root; the database is ignored by Git. Open `bank.db` in DB Browser for SQLite to browse the `bank` table or run the queries in `sql/analysis.sql`.

The queries examine response rates by overall population, job, age, campaign contact count, job within education level, month, previous campaign outcome, and balance group. Results below are from all 45,211 rows in `bank-full.csv`:

| Question | Result | What the bank should do |
|---|---|---|
| What is the overall response rate? | 11.70% (5,289 customers) | Use this as a baseline when evaluating future campaigns. |
| Which jobs respond most? | Students 28.68%; retired customers 22.79%. | Test tailored messaging for these groups, while monitoring response and cost per acquisition. |
| How does response vary by age? | Customers aged 60+ respond at 33.63%, versus 9.40% for ages 45–59. | Consider a carefully measured outreach pilot for older customers and ensure channels and messaging are suitable. |
| How does response vary by number of campaign contacts? | 14.60% after one contact, falling to 6.41% for five or more. | Avoid repeated contact without evidence of value; set contact limits and track opt-outs. This is an association, not proof that extra calls cause lower response. |
| Which jobs lead within education levels? | Retired customers lead for primary (22.39%) and tertiary education (27.60%); students lead for secondary education (29.72%). | Use these combinations as hypotheses for targeted tests, not as fixed rules; groups with fewer than 200 customers are excluded. |
| Which months have the highest response? | March 51.99%, September 46.46%, December 46.73%, and October 43.77%; each has fewer than 800 customers. | Test seasonal outreach and collect more evidence before scaling, since these high-rate months have relatively small samples. |
| Does previous campaign outcome matter? | 64.73% after a previous success, compared with 12.61% after failure and 9.16% when outcome is unknown. | Prioritize appropriate follow-up with previously successful customers, subject to consent and contact-frequency rules. |
| How does response vary by balance? | 15.36% for balances of 1,000–4,999 and 15.49% for 5,000+; 5.58% for negative balances. | Treat balance bands as descriptive signals only; validate any targeting strategy and avoid assuming balance causes response. |

A Pearson chi-square test of independence found that response differs by job (`χ²(11) = 836.11`, `p = 3.34 × 10⁻¹⁷²`). This is strong evidence of an association in this dataset, not evidence that job causes a response. The query definitions and balance boundaries are in `sql/analysis.sql`.

---

## Five-model benchmark

The current benchmark evaluates the following models with the same fixed 5-fold stratified split:

1. Logistic Regression
2. Random Forest
3. XGBoost
4. LightGBM
5. CatBoost

Primary ranking metric:

- ROC-AUC

---

## Verified pre-campaign benchmark results

The current realistic pre-campaign benchmark is:

| Model | Precision | Recall | F1-Score | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| CatBoost | 0.614344 | 0.257516 | 0.362910 | 0.455778 | 0.803185 |
| LightGBM | 0.626901 | 0.249386 | 0.356824 | 0.451555 | 0.801273 |
| XGBoost | 0.586062 | 0.263944 | 0.363968 | 0.431685 | 0.787370 |
| Random Forest | 0.616500 | 0.233125 | 0.338318 | 0.417486 | 0.780124 |
| Logistic Regression | 0.649825 | 0.175080 | 0.275842 | 0.403950 | 0.765412 |

This shows the real-world performance range for a pre-campaign selection model and confirms that the post-contact benchmark is not a valid deployment target.

---

## Final model evaluation

The selected deployment model is CatBoost trained on the leakage-safe pre-campaign feature set.

| Model | Precision | Recall | F1-Score | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| CatBoost (Pre-Campaign) | 0.614344 | 0.257516 | 0.362910 | 0.455778 | 0.803185 |

This is the metric profile reflected in the app and the saved production artifact.

---

## Model B feature importance

The feature importance ranking below comes from the real pre-campaign deployment model (Model B), not the post-contact model.

| Rank | Feature | Importance |
|---:|---|---:|
| 1 | day | 13.183147 |
| 2 | poutcome_success | 11.945380 |
| 3 | balance | 7.796249 |
| 4 | age | 6.514122 |
| 5 | contact_unknown | 6.149588 |
| 6 | pdays | 5.012282 |
| 7 | campaign | 4.998845 |
| 8 | month_apr | 2.951557 |
| 9 | housing_yes | 2.934057 |
| 10 | month_jun | 2.461419 |

These rankings are useful for explaining which pre-campaign signals matter most in the real deployment scenario.

---

## Deployment artifacts

The production model is saved as:

- `final_model_cb_tuned.pkl`
- `Feature_columns.pkl`

These are used by the app to ensure the feature order and input schema match the trained CatBoost model.

---

## Application usage

Run the app locally with:

```bash
streamlit run app.py
```

The Streamlit interface is designed for pre-campaign customer prioritization. It should not rely on post-call variables such as `duration`.

---

## Project files

- `app.py` — Streamlit UI for the pre-campaign workflow
- `baseline_model_evaluation.py` — benchmark and leakage comparison logic
- `final_model_cb_tuned.pkl` — final tuned CatBoost model
- `Feature_columns.pkl` — exact feature order used by the model
- `bank-full.csv` — bank marketing dataset
- `sql/load.py` — creates the local SQLite database from the CSV
- `sql/analysis.sql` — descriptive response-rate queries
- `requirements.txt` — project dependencies
- `README.md` — project overview and methodology

---

## ⚖️ Empirical Proof: Data Leakage & Model Benchmark

To demonstrate why post-contact features cannot be used for pre-campaign targeting, we benchmarked the pipeline under two setups:

- **Model A (Post-Contact / Leaked):** Includes `duration` (call length in seconds).
- **Model B (Pre-Campaign / Production):** Excludes `duration` (only pre-call signals).

| Model | Post-Contact ROC-AUC (Model A) | Pre-Campaign ROC-AUC (Model B) | Performance Inflation / Gap |
|---|---:|---:|---:|
| **CatBoost** | **0.9350** | **0.8032** | **+0.1318** |
| LightGBM | 0.9322 | 0.8013 | +0.1309 |
| XGBoost | 0.9338 | 0.7874 | +0.1464 |
| Random Forest | 0.9280 | 0.7801 | +0.1479 |
| Logistic Regression | 0.9060 | 0.7654 | +0.1406 |

> **Why this proves leakage:** Including `duration` inflates ROC-AUC by more than 13% across models. Since `duration` is only known after the call starts, it cannot be used in any fair pre-campaign targeting system. The realistic production benchmark is Model B, not Model A.

### Current benchmark visuals

```mermaid
xychart-beta
    title "Pre-Campaign ROC-AUC Benchmark"
    x-axis ["CatBoost", "LightGBM", "XGBoost", "Random Forest", "Logistic Regression"]
    y-axis "ROC-AUC" 0.70 --> 0.82
    bar [0.803, 0.801, 0.787, 0.780, 0.765]
```

```mermaid
xychart-beta
    title "Top Model B Feature Importance"
    x-axis ["day", "poutcome_success", "balance", "age", "contact_unknown", "pdays", "campaign", "month_apr", "housing_yes", "month_jun"]
    y-axis "Importance" 0 --> 15
    bar [13.18, 11.95, 7.80, 6.51, 6.15, 5.01, 5.00, 2.95, 2.93, 2.46]
```

### Recent update

The project was refreshed to remove the stale post-contact benchmark, keep the five-model pre-campaign evaluation, and align the deployed CatBoost model with the real Model B metrics (ROC-AUC ≈ 0.803). The app and README now emphasize the pre-campaign deployment workflow and the Model B feature-importance ranking.
