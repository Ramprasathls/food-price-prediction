# 🥕 Food Price Prediction: ARIMA vs. LSTM vs. XGBoost

An end-to-end machine learning pipeline that forecasts food prices from economic, agricultural and weather indicators. It compares a classical time-series model (**ARIMA**), a deep learning model (**LSTM**) and a gradient-boosted tree model (**XGBoost**), and evaluates them with time-ordered cross-validation.

Final project for **IS 517 – Methods of Data Science** at the **University of Illinois Urbana-Champaign** (Spring 2025).

> Team project. The original repository is [rahulb6/MoDS_FinalProject](https://github.com/rahulb6/MoDS_FinalProject): the team built the project together locally, and Rahul Balasubramani committed it. This copy keeps that commit history and adds documentation and cleanup.

---

## Pipeline

```
Synthetic dataset ─► Feature engineering ─► EDA ─► Model training ─► Evaluation ─► 3-day forecast
(notebook)           (lags, rolling means,   (eda.py)  (new.py,        (analysis.py)   (prediction.py)
                      interactions)                     train.py)
```

| Step | File | What it does |
|---|---|---|
| Data generation | `FoodPricePrediction_dataset.ipynb` | Generates 1,000 synthetic daily records (2010–2023) with 16 features: inflation, exchange rate, GDP growth, crop yield, fertilizer price, water availability, temperature, rainfall, humidity, transport cost, demand index, previous price and more |
| Feature engineering | `new.py`, `train.py` | Price lags, 3-period rolling averages (rainfall, temperature, transport cost), first differences (GDP growth, demand) and interaction terms (rainfall × demand, temperature × crop yield and others) |
| EDA | `eda.py` | Descriptive statistics, correlation matrix, target distribution |
| Training | `new.py` | ARIMA(5,1,0) on monthly mean prices, a 2-layer LSTM (64 → 32 units, dropout, early stopping) on 12-month windows, and an XGBoost pipeline with one-hot encoding + scaling |
| Tuning & importance | `train.py` | Regularized XGBoost (depth 3, column subsampling, L2, γ) with `TimeSeriesSplit` CV, plus feature-importance analysis |
| Evaluation | `analysis.py` | RMSE, MAE, MAPE and R² for all three models, with actual-vs-predicted plots |
| Forecasting | `prediction.py` | 3-day price forecast per food type with an empirical 95% prediction interval |

---

## Results

<p align="center">
  <img src="new_outputs/xg.png" width="48%" alt="XGBoost actual vs predicted">
  <img src="final_output/filtered_feature_importance_top10.png" width="48%" alt="XGBoost feature importance">
</p>

**Out-of-sample performance** (5-fold time-ordered cross-validation on `food_price_prediction_dataset.csv`):

| Model | RMSE | MAE | R² |
|---|---|---|---|
| Naive baseline (price = previous price) | **0.35** | **0.27** | **0.98** |
| XGBoost (engineered features) | 0.60 | 0.47 | 0.95 |
| Mean baseline | 2.66 | 2.30 | 0.00 |

- **XGBoost** fits well (R² ≈ 0.95 out of sample, 0.99 in sample) and relies almost entirely on `Previous_Price` (~75% of importance) and its lag (~23%).
- **LSTM** collapsed to predicting a near-constant value (about 5.0). With only 168 monthly averages to learn from, it had too little signal.
- **ARIMA** on monthly averages did not beat a simple mean forecast on a 12-month holdout (RMSE 1.57 vs. 1.37).

## What we learned

This project taught as much about **evaluating** models as building them:

1. **Check the data-generating process.** In the synthetic dataset, `Food_Price` is defined as `Previous_Price × U(0.9, 1.1)`, and every other feature is independent random noise. That is exactly what the models found. Previous price dominates, and the weather and economic features add nothing.
2. **Always compare against a naive baseline.** A one-line "tomorrow's price = today's price" rule beats the tuned XGBoost model. Without that comparison, an R² of 0.95 looks like a great result.
3. **In-sample metrics mislead.** The actual-vs-predicted plot above is scored on training data (R² 0.99). Time-ordered cross-validation gives the honest number.
4. **Model complexity has to match the data.** The deep learning model underperformed the simplest baselines on a small, low-signal time series.

**Next steps:** retrain on real price data (e.g. the World Food Programme or USDA price series) with real weather and macro indicators, and benchmark every model against naive and seasonal-naive baselines.

---

## Run it

```bash
git clone https://github.com/Ramprasathls/food-price-prediction.git
cd food-price-prediction
pip install -r requirements.txt

python new.py          # train ARIMA, LSTM and XGBoost; saves models to models/
python eda.py          # EDA charts
python analysis.py     # evaluate saved models
python prediction.py   # 3-day forecast with 95% prediction intervals
```

**Repository layout**

| Folder | Contents |
|---|---|
| `final_output/` | Engineered datasets, final trained models and the charts used in the report |
| `models/` | Model versions from different training iterations |
| `output/`, `new_outputs/` | Charts from earlier and later iterations (correlation matrix, feature importance, actual-vs-predicted per model) |

## Changes in this copy

Compared with the original repository:
- Added this README, `requirements.txt` and `.gitignore`, and removed macOS `.DS_Store` files
- Replaced absolute file paths (specific to one laptop) with relative paths so the scripts run from the repo root
- `prediction.py` now reports a **95% prediction interval built from out-of-sample cross-validation residuals**, in place of a placeholder confidence score

---

## Tech stack

**Python** · pandas · NumPy · scikit-learn · XGBoost · statsmodels (ARIMA) · TensorFlow/Keras (LSTM) · Matplotlib · Seaborn

## Team

IS 517 Methods of Data Science, UIUC, Spring 2025. Built together by the team; all members contributed to the design, modeling and analysis.

- **Rahul Balasubramani** – [GitHub](https://github.com/rahulb6) (maintained the original repository)
- **Ramprasath Loganda Sureshbabu** – [GitHub](https://github.com/Ramprasathls)
- **Rohith Jagadeesan**
