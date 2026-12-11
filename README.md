# Football Player Market Value Prediction

A Data Science and Machine Learning project that analyzes football player data and predicts market values using historical valuation information.

## Project Overview

The objective is to develop and evaluate a machine learning workflow for estimating football players' market values.

The project covers the following stages:

1. Data Understanding and Exploration
2. Data Cleaning and Quality Assessment
3. Exploratory Data Analysis (EDA)
4. Feature Engineering
5. Data Preparation
6. Model Building
7. Model Evaluation and Improvement
8. Generalization and Cold-Start Analysis

## Dataset

**Source:** [Kaggle – Player Scores](https://www.kaggle.com/datasets/davidcariboo/player-scores)

The dataset contains 12 CSV tables covering players, clubs, competitions, matches, appearances, transfers, and player valuations.

| Description | Count |
|---|---:|
| Tables | 12 |
| Columns | 163 |
| Total records | 7,497,433 |
| Players | 50,149 |
| Player valuation records | 656,301 |

The original and cleaned CSV files are not included in this repository because of their size.

## 1. Data Understanding and Exploration

This stage examined the dataset structure and relationships.

**Deliverables:**
- Data Overview
- Reviewed Data Dictionary
- Data Quality Report
- Database Relationships Report
- Database Relationships Diagram
- Dataset Inspection Script
- Person 1 Handover Report

Key findings:
- 12 tables and 163 columns.
- 7,497,433 total records.
- No exact duplicate rows in the original tables.
- Some database relationships have partial coverage.
- Some column descriptions require additional source verification.

## 2. Data Cleaning and Quality Assessment

This stage investigated missing values, inconsistent data types, invalid values, and suspicious measurements.

Key results:
- Approximately 2.99% of all cells were missing.
- Missing-value patterns were investigated.
- Data types were reviewed and corrected.
- Suspicious player height values were investigated.
- Original row counts were preserved.
- All 12 cleaned datasets passed the implemented data-type validation checks.

Structural missing values were documented instead of being blindly replaced or removed.

## 3. Exploratory Data Analysis

The EDA stage examined player characteristics and market value distributions.

Main observations:
- Market values are strongly right-skewed.
- The median market value in the original valuation records was €500,000.
- The mean player age was approximately 25.25 years in the analyzed records.
- Market value distributions differ across playing positions.
- Attackers had a higher median market value than the other broad position groups in the analyzed data.
- Height alone did not show a clear relationship with market value.

## 4. Feature Engineering

Historical valuation features were created, including:

- `age`
- `year`
- `month`
- `previous_market_value`
- `previous_2_market_value`
- `previous_3_market_value`
- `previous_value_change_pct`
- `days_since_previous_valuation`
- `log_market_value`

Previous valuation features were calculated using earlier records for the same player.

The resulting modeling dataset contained 614,773 records.

## 5. Data Preparation

A chronological split was used to evaluate predictions on later periods.

| Dataset | Period | Records |
|---|---|---:|
| Training | Before 2024 | 506,358 |
| Validation | 2024 | 44,063 |
| Testing | 2025 | 44,007 |
| Holdout | 2026 through June 12 | 20,345 |

This approach helps evaluate how the model performs on later valuation records rather than randomly mixing dates.

## 6. Model Building

The following approaches were tested:

- Previous Market Value Baseline
- Ridge Regression
- Random Forest Regressor
- HistGradientBoosting Regressor

Random Forest was selected for the historical-value prediction task based on its validation performance.

## 7. Model Evaluation

The selected Random Forest model was evaluated on the 2025 test period and the 2026 holdout period.

### Main Results

| Metric | 2025 Test | 2026 Holdout |
|---|---:|---:|
| MAE | €482,858 | €538,307 |
| RMSE | €1,457,115 | €1,627,767 |
| R² | 0.9731 | 0.9713 |
| Baseline MAE | €542,862 | €617,580 |
| MAE improvement | 11.1% | 12.8% |

The Random Forest model outperformed the previous-market-value baseline in both periods.

**Important:** R² is not prediction accuracy. MAE and RMSE measure prediction errors in euros.

## 8. Generalization Analysis

The model was evaluated separately on players present and absent from the model's training data.

The results showed that performance varies across player groups and evaluation periods.

In particular, the model did not consistently outperform the baseline for unseen players in the 2026 holdout.

Here, "unseen player" means a player absent from the model's training data. It does not necessarily mean that the player had no previous market valuation.

## 9. Cold-Start Experiment

A separate experiment investigated predicting a player's first recorded market valuation without using previous market value.

Two models were examined:

- **Core Model:** Age, year, and month.
- **Extended Model:** Age, year, month, height, position, sub-position, and preferred foot.

The Extended Model was selected on validation, but it did not demonstrate a meaningful improvement over the median baseline.

| Metric | 2025 Test | 2026 Holdout |
|---|---:|---:|
| Model MAE | €242,885 | €251,474 |
| Baseline MAE | €240,234 | €252,061 |
| MAE improvement | -1.10% | 0.23% |
| R² | -0.0232 | -0.0193 |

The cold-start experiment is considered exploratory and is not treated as a reliable replacement for the baseline.

## Key Findings

- Previous market value is the strongest feature in the historical-value model.
- It accounted for approximately 96.6% of the reported Random Forest feature importance.
- The historical-value model outperformed the baseline on the 2025 test and 2026 holdout periods.
- Performance varies across player groups and time periods.
- The cold-start experiment did not establish a meaningful advantage over a simple median baseline.

## Limitations

- Market values are estimates, not guaranteed transfer fees.
- The target variable has a highly skewed distribution.
- Historical model performance does not guarantee future performance.
- Some player profile attributes may reflect current rather than historical information. Their availability at each historical prediction date has not been independently verified.
- The cold-start model did not demonstrate a reliable improvement over its baseline.
- Some dataset relationships have partial coverage.
- The 2026 holdout includes records only through June 12, 2026.

## Repository Structure

```text
football-market-value-prediction/
│
├── cleaned_data/                 # Local cleaned CSV files (not committed)
│
├── reports/
│   ├── eda/
│   ├── features/
│   ├── prepared/
│   ├── models/
│   ├── evaluation/
│   ├── improvement/
│   ├── final_audit/
│   └── cold_start_model/
│
├── inspect_dataset.py
├── apply_data_types.py
├── validate_data_types.py
├── eda_analysis.py
├── feature_engineering.py
├── prepare_model_data.py
├── train_models.py
├── improve_models.py
├── final_model_audit.py
├── cold_start_analysis.py
├── train_cold_start_model.py
│
├── .gitignore
├── requirements.txt
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/7oka446732-cell/football-market-value-prediction.git
cd football-market-value-prediction
```

Install the main dependencies:

```bash
py -m pip install pandas numpy scikit-learn matplotlib joblib openpyxl
```

Place the cleaned CSV files in the local `cleaned_data/` directory before running the scripts.

Run scripts from the repository root, following the required input files and workflow for each stage.

## Data Availability

The original dataset is available from Kaggle:

[Player Scores Dataset](https://www.kaggle.com/datasets/davidcariboo/player-scores)

The dataset is not redistributed in this repository. Users should obtain it from its original source and follow its terms of use.

## Conclusion

This project demonstrates a complete Data Science workflow for football player market value analysis.

The main result is a Random Forest model that improves on a previous-value baseline for later-period predictions. The separate cold-start experiment highlights the difficulty of estimating a player's first recorded market value using the available profile information.

The project emphasizes data quality, chronological evaluation, model comparison, and transparent reporting of limitations.