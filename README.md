# House Price Prediction Using Voting Regression

An end-to-end supervised machine learning project that estimates residential property sale prices (`price`) using the King County House Sales dataset (`kc_house_data.csv`). The final model combines the top three performing regression algorithms—**Random Forest**, **Gradient Boosting (GBM)**, and **XGBoost**—in an equal-weighted **Voting Regressor** ensemble to reduce variance and improve generalization.

---

## Project Overview

- **Problem Type:** Supervised Continuous Regression
- **Target Variable:** `price` (sale price in USD)
- **Dataset:** King County House Sales (`kc_house_data.csv` — 21,613 rows, 21 columns, 0 missing values)
- **Ensemble Strategy:** Equal-weighted `VotingRegressor` (`weights=[1, 1, 1]`) combining tuned:
  - `RandomForestRegressor`
  - `GradientBoostingRegressor`
  - `XGBRegressor`
- **Explainability:** SHAP (`KernelExplainer` beeswarm summary, heatmap, and single-property waterfall plots)

---

## Repository Structure

```text
├── house_price_prediction_voting_regressor.ipynb   # Main Jupyter Notebook
├── kc_house_data.csv                               # King County housing dataset
├── README.md                                       # Project documentation
├── house_price_model.pkl                           # Generated after running the notebook
└── zip_means.pkl                                   # Generated zipcode target-encoding map
```

---

## Feature Engineering

1. **Temporal & Age-Based Features**
   - `house_age`: `2026 - yr_built`
   - `is_renovated`: Binary flag (`1` if `yr_renovated > 0`, else `0`)
   - `years_since_renovation`: Years since last renovation, or `house_age` if never renovated
2. **Spatial / Geographic Features**
   - `zipcode_encoded`: Target encoding using mean `price` per `zipcode` (fitted strictly on the training split to prevent data leakage)
   - `lat_bin`, `long_bin`: Coordinates rounded to 1 decimal place (~11 km grid)
3. **Space & Size Ratios**
   - `living_to_lot_ratio`: `sqft_living / sqft_lot`
   - `bath_to_bed_ratio`: `bathrooms / (bedrooms + 1)`
   - `living_space_pct`: `sqft_above / sqft_living`

---

## Model Benchmarking Results

### Baseline Comparison (Test Set)

| Model | Train R² | Test R² | Test RMSE ($) | Test MAE ($) |
| :--- | :---: | :---: | :---: | :---: |
| **XGBoost Regressor** | 0.9732 | **0.8726** | **138,755.04** | **75,260.67** |
| **Gradient Boost Regressor** | 0.9060 | **0.8605** | **145,240.92** | **79,506.91** |
| **Random Forest Regressor** | 0.9810 | **0.8526** | **149,285.13** | **76,776.65** |
| Lasso | 0.7959 | 0.7896 | 178,338.93 | 103,825.20 |
| Linear Regression | 0.7959 | 0.7896 | 178,339.83 | 103,826.76 |
| Ridge | 0.7959 | 0.7896 | 178,344.11 | 103,806.65 |
| Decision Tree | 0.9992 | 0.7198 | 205,807.51 | 106,730.81 |
| K-Neighbors Regressor | 0.7914 | 0.6639 | 225,399.66 | 110,062.71 |

### Final Tuned Ensemble (Voting Regressor: RF + GBM + XGBoost)

| Split | R² Score | RMSE ($) |
| :--- | :---: | :---: |
| **Train** | 0.9712 | 61,301.98 |
| **Test** | **0.8762** | **136,814.45** |

---

## Key Pricing Drivers (SHAP)

The top three global drivers of predicted house price are:
1. **`zipcode_encoded`** — Location value tier
2. **`grade`** — Construction quality and craftsmanship
3. **`sqft_living`** — Interior living space

---

## How to Run

1. Install dependencies:
   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn xgboost shap joblib jupyter
   ```
2. Keep `kc_house_data.csv` in the same directory as `house_price_prediction_voting_regressor.ipynb`.
3. Open and run the notebook:
   ```bash
   jupyter notebook house_price_prediction_voting_regressor.ipynb
   ```
4. Running the notebook will train the models, generate SHAP plots, save `house_price_model.pkl` and `zip_means.pkl`, and execute a sample prediction via `predict_house_price(sample_house)`.

---

## Tech Stack

- **Language:** Python 3
- **Data Analysis:** `pandas`, `numpy`
- **Visualization:** `matplotlib`, `seaborn`
- **Machine Learning:** `scikit-learn`, `xgboost`, `joblib`
- **Explainability:** `shap`
- **Environment:** Jupyter Notebook / Google Colab
