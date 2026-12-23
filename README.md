# Customer Churn Prediction

An end-to-end machine learning project that predicts which telecom customers are likely to leave, explains **why** for each customer, and turns the prediction into a retention plan with a business-driven decision threshold.

Built on the public **IBM Telco Customer Churn** dataset (7,043 real-format customer records). Four models are compared with cross-validation, the best one is tuned, and the final numbers come from a held-out test set that is never used for training or for picking the threshold.

![tests](https://github.com/ELKHOMS/customer-churn-prediction/actions/workflows/tests.yml/badge.svg)
![python](https://img.shields.io/badge/python-3.10%2B-blue) ![license](https://img.shields.io/badge/license-MIT-green)

**Live demo:** https://elkhoms-churn-prediction.streamlit.app (the model trains on first start, so the first visit after a restart takes about a minute)

## Results

Held-out test set: 1,409 customers (20%, stratified), churn rate 26.5%.

| | ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| **Logistic Regression (tuned), threshold 0.57** | **0.846** | **0.653** | 0.549 | 0.743 | 0.632 |
| Same model, default threshold 0.50 | 0.846 | 0.653 | 0.516 | 0.797 | 0.626 |
| Baseline: no model (predict the churn rate) | 0.500 | 0.265 | - | - | - |

At the chosen threshold the model finds **278 of the 374 churners (74%)** in the test set, and about 55% of the customers it flags really churn.

Model comparison, 5-fold stratified cross-validation on the training set (5,634 customers):

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Logistic Regression | 0.846 | 0.660 | 0.520 | 0.793 | 0.628 |
| XGBoost | 0.845 | 0.659 | 0.536 | 0.778 | 0.635 |
| Random Forest | 0.844 | 0.656 | 0.567 | 0.715 | 0.632 |
| Gradient Boosting (HistGB) | 0.840 | 0.645 | 0.546 | 0.753 | 0.633 |

**What these numbers say:** all four models land within 0.006 ROC-AUC of each other, so this dataset's signal is mostly captured by a linear model. Logistic regression was kept because it ties the best score and its per-customer explanations are exact and easy to defend to a business team.

| ROC curve | Precision-recall curve |
|---|---|
| ![roc](docs/images/roc_curve.png) | ![pr](docs/images/pr_curve.png) |

## What drives churn

| Average SHAP contribution | Churn rate by contract |
|---|---|
| ![shap](docs/images/shap_mean.png) | ![contract](docs/images/churn_by_contract.png) |

From the data (all 7,043 customers):

- **Contract type is the clearest signal:** month-to-month 42.7% churn, one-year 11.3%, two-year 2.8%.
- **The first months are the riskiest:** 52.9% of customers with ≤ 6 months left, vs 9.5% of those with more than 4 years.
- **Payment method:** electronic-check payers churn at 45.3%, automatic card/bank payers at 15-17%.
- **Fibre without protection:** fibre customers with no tech support and no online security churn at 55%.

These are associations in observational data, not proven causes. The recommended actions in the app are hypotheses a retention team should A/B test.

## Features

- **Data validation:** uploaded files are checked for missing columns, unknown category values and non-numeric numbers, with clear error messages.
- **Cleaning:** `TotalCharges` is stored as text with 11 blanks; all 11 are brand-new customers (tenure 0), so they get 0.
- **Feature engineering** (computed per row, inside the pipeline): number of add-on services, average monthly spend, current bill vs historical average, tenure group, automatic payment, has family, security + support bundle.
- **No data leakage:** the split happens first; scaling and one-hot encoding are fitted inside the scikit-learn `Pipeline`, so only on training folds; the customer ID and target are never features; the decision threshold is chosen on out-of-fold *training* predictions, not on the test set.
- **Imbalance handling:** class weights (`balanced`, `scale_pos_weight` for XGBoost) and PR-AUC as the selection metric.
- **Model comparison** with 5-fold stratified CV on ROC-AUC, PR-AUC, precision, recall and F1.
- **Hyperparameter tuning** with `RandomizedSearchCV` on the best model.
- **Explainability:** permutation importance (model-agnostic) and SHAP values (LinearExplainer / TreeExplainer), grouped back to original columns so a reason reads "Contract: Month-to-month".
- **Per-customer output:** probability, risk band (High / Medium / Low), top 3 reasons, and up to 3 retention actions that match the customer's profile.
- **Business threshold:** the app finds the threshold that maximises expected profit from your own assumptions (value of a saved customer, cost of an offer, offer success rate).
- **Saved model** with metadata (version, date, threshold, metrics). Loading checks the scikit-learn version and asks for a retrain if it differs.
- **Dashboard** (Streamlit) and **CLI**.

## Dashboard

`streamlit run app.py` opens five tabs:

1. **Churn drivers:** KPIs and churn rate by contract, tenure, payment method, internet service and add-on services.
2. **Model performance:** CV comparison, test metrics vs baseline, ROC and PR curves, live confusion matrix with a threshold slider, and the profit-based threshold calculator.
3. **Explainability:** permutation importance, mean SHAP contribution and written findings.
4. **Predict a customer:** a form; returns a probability gauge, risk band, reasons and suggested actions.
5. **Score a file:** upload a CSV, see risk bands, expected revenue at risk, filter and download predictions.

<!-- App screenshots: run the app and save them to docs/screenshots/, then uncomment.
![Model performance](docs/screenshots/performance.png)
![Predict a customer](docs/screenshots/predict.png)
![Score a file](docs/screenshots/batch.png)
-->

Example of the business threshold: if a saved customer is worth $769 (12 months of the average bill), an offer costs $50 and 30% of contacted churners stay, the best threshold on the test set is **0.39**, for an expected profit of about **$40,750** on the 1,409 test customers.

## Architecture

```mermaid
flowchart LR
    A[(Telco CSV)] --> B[data.py<br/>validate · clean]
    B --> C[train/test split<br/>80/20 stratified]
    C -->|train| D[Pipeline<br/>ChurnFeatures → scale/one-hot → model]
    D --> E[5-fold CV<br/>4 models]
    E --> F[RandomizedSearchCV<br/>best model]
    F --> G[threshold from<br/>out-of-fold predictions]
    G --> H[(models/<br/>joblib + metadata)]
    C -->|test, once| I[final metrics]
    H --> J[predict.py<br/>probability · band · actions]
    H --> K[explain.py<br/>SHAP · permutation]
    J --> L[Streamlit app / CLI]
    K --> L
```

```
customer-churn-prediction/
├── app.py                 # Streamlit dashboard
├── churn/
│   ├── data.py            # loading, validation, cleaning
│   ├── features.py        # ChurnFeatures transformer + preprocessing
│   ├── modeling.py        # models, CV, tuning, threshold, metrics, save/load
│   ├── explain.py         # permutation importance, SHAP, reasons
│   ├── predict.py         # scoring, risk bands, retention actions
│   └── __main__.py        # CLI: train / predict
├── data/telco_customer_churn.csv
├── reports/               # metrics.json, cv_results.csv, feature_ablation.csv, permutation_importance.csv
├── scripts/make_report.py # rebuilds reports/ and docs/images/
└── tests/                 # 23 tests
```

## Installation and usage

Requires Python 3.10+. Training uses at most 4 CPU workers and respects container CPU limits; set `CHURN_N_JOBS` to override.

```bash
git clone https://github.com/ELKHOMS/customer-churn-prediction.git
cd customer-churn-prediction
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python -m churn train                  # about 30 seconds; saves models/
streamlit run app.py                   # http://localhost:8501
python -m churn predict data/telco_customer_churn.csv --out predictions.csv
```

The app trains the model automatically if `models/` is empty, so `python -m churn train` is optional.

## Dataset

**IBM Telco Customer Churn** (`data/telco_customer_churn.csv`), a public sample dataset published by IBM ([IBM/telco-customer-churn-on-icp4d](https://github.com/IBM/telco-customer-churn-on-icp4d), also on Kaggle as "Telco Customer Churn"). 7,043 customers of a fictional telecom company in California, 21 columns: demographics, account (tenure, contract, billing, charges), services, and whether they left in the last month (`Churn`). It is an IBM sample built for teaching, not a live company's data, so findings describe this dataset.

## Testing

```bash
pip install -r requirements-dev.txt
python -m churn train
pytest -q
```

23 tests cover: dataset shape and cleaning rules, schema validation, that engineered features never use the target, engineered feature values, metric calculations on hand-checked examples, the profit threshold, a full training run that must beat the baseline with a stratified hold-out, valid probabilities, model save/load round-trip, the scikit-learn version check, risk bands, recommendations, explanations grouped by original column, scoring a risky vs a loyal customer, and the Streamlit app (all tabs, the prediction form and the threshold slider) run headlessly.

## An honest finding: feature engineering

`reports/feature_ablation.csv` compares each model with raw columns only vs raw + engineered features (5-fold CV):

| Model | PR-AUC raw | PR-AUC raw + engineered |
|---|---|---|
| Logistic Regression | 0.660 | 0.660 |
| Random Forest | 0.658 | 0.656 |
| Gradient Boosting | 0.657 | 0.645 |
| XGBoost | 0.667 | 0.659 |

The engineered features **did not improve accuracy**; the raw columns already contain the information (e.g. average spend is TotalCharges / tenure). They are kept because they make the explanations and recommendations readable ("bill went up vs average", "only 1 add-on service"). Raw-feature XGBoost has the best CV PR-AUC in this table, but the gap to logistic regression (0.007) is within the fold-to-fold variation.

## Future improvements

- Probability calibration check (reliability curve) before using probabilities as expected values
- Survival analysis (time until churn) instead of a yes/no label
- Cost-sensitive training with real retention-campaign costs
- Monitoring for data drift when new customer files are scored
- FastAPI endpoint for scoring from other systems

## License

MIT. See [LICENSE](LICENSE). The dataset belongs to IBM and is used as published for learning purposes.
