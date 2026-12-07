# Loan Default Prediction (PRCP-2)

A Home Credit–style credit risk project. The notebook `PRCP-2_fixed.ipynb` combines seven related data files into one table (one row per client), explores it, and trains models to predict which clients will default on a loan.

- **Target:** `TARGET` (1 = defaulter, 0 = repaid)
- **Clients:** 307,511, of whom 8.07% defaulted (about 11.4 : 1 imbalance)
- **Best model:** XGBoost, test ROC-AUC about 0.786

## Data

The notebook downloads the CSVs from a shared Google Drive folder with `gdown` into a local `data/` folder. Files already downloaded are skipped, so reruns are fast.

| File | Content | Granularity |
|---|---|---|
| `application_train` | Current loan application and `TARGET` | one row per client |
| `bureau` | Credits from other institutions | one row per credit |
| `bureau_balance` | Monthly status of bureau credits | one row per credit-month |
| `previous_application` | Earlier Home Credit applications | one row per application |
| `POS_CASH_balance` | Monthly point-of-sale / cash loan balances | one row per month |
| `credit_card_balance` | Monthly credit card balances | one row per month |
| `installments_payments` | Repayment history | one row per payment |

The largest file has about 27.3 million rows, so a machine with plenty of RAM is recommended.

## Workflow

**Task 1: Data analysis**
1. **Build the dataset:** summarize each history file per client (mean, max, min, count) and merge into one table. Adds card utilization, late-payment and underpayment features. The placeholder value `365243` is replaced with NaN.
2. **Structure and target analysis:** shape, dtypes, class imbalance.
3. **Missing values:** analysis by column and source file. 23 near-empty columns were dropped and 5 `HAS_*` flags added to keep the "no history" signal. The rest were filled by column type.
4. **Outliers:** IQR detection, boxplots, and capping key columns at the 1st and 99th percentiles. No rows were deleted.
5. **Univariate, bivariate and correlation analysis:** EXT_SOURCE_1/2/3 are the strongest predictors. Younger age and shorter employment go with higher default rates.
6. **Feature engineering:** credit/income, annuity/income, annuity/credit and employed-days/age ratios.
7. **Transformation:** `log1p` on skewed continuous columns.

**Task 2: Modelling**
1. **Preparation:** drop constant and redundant columns, one-hot encode low-cardinality text columns, frequency-encode `OCCUPATION_TYPE` and `ORGANIZATION_TYPE`.
2. **Split and scale:** stratified 80/20 train/test split (246,008 / 61,503), then standard scaling.
3. **Models:** Logistic Regression, KNN, linear SVM (SGD), Decision Tree, Random Forest, Gradient Boosting and XGBoost. Imbalance is handled with class weights.
4. **Tuning:** `RandomizedSearchCV` (10 combinations, 3-fold stratified CV) on XGBoost.
5. **Evaluation:** ROC-AUC, PR-AUC, precision, recall and F1 for the defaulter class.
6. **Cutoff selection:** chosen by F1 on out-of-fold predictions.
7. **Feature importance and risk segments.**

## Results

ROC-AUC on the held-out test set, as reported in the notebook:

| Model | ROC-AUC |
|---|---|
| XGBoost (default) | 0.786 |
| XGBoost (tuned) | 0.785 |
| Gradient Boosting | 0.778 |
| Logistic Regression (balanced) | 0.775 |
| Random Forest | 0.761 |
| Linear SVM | 0.753 |
| Decision Tree | 0.719 |
| KNN | 0.668 |

Tuning did not improve XGBoost; the difference is within noise.

**Cutoff:** a probability cutoff of 0.65 maximizes defaulter F1. On the test set it gives precision 0.27, recall 0.45 and F1 0.34, versus precision 0.19, recall 0.67 and F1 0.29 at 0.5. The cutoff is a business decision.

**Risk segments (test set):**

| Segment | Predicted probability | Share of clients | Actual default rate |
|---|---|---|---|
| Low | below 0.40 | 57% | 2.7% |
| Medium | 0.40 to 0.65 | 30% | 9.7% |
| High | 0.65 or more | 14% | 26.8% |

The High segment holds about 45% of all defaulters. The top features are EXT_SOURCE_3 and EXT_SOURCE_2. Importance is spread thinly, and 10 of the top 20 features come from the supporting files, so combining them was worthwhile.

## Getting started

Requirements: Python 3.9+, Jupyter, and these packages:

```
numpy pandas matplotlib seaborn scikit-learn xgboost gdown
```

```bash
pip install numpy pandas matplotlib seaborn scikit-learn xgboost gdown jupyter
jupyter notebook PRCP-2_fixed.ipynb
```

Run the cells top to bottom. The first cell installs `gdown` and `xgboost` via `%pip`. Internet access is needed on the first run to download the data.

## Notes

- Step 13 frees the raw tables and casts numeric columns to `float32` to reduce memory use.
- The notebook ends with a model comparison report and a report on challenges faced.
- Feature importance shows association, not causation.
