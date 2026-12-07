import pandas as pd
import numpy as np
import joblib
from datetime import timedelta
from sklearn.base import clone
from sklearn.model_selection import TimeSeriesSplit

# Load model and data
data = pd.read_csv(r"final_output/new_engineered_dataset.csv")
model = joblib.load(r"final_output/xgboost_model.pkl")

# Preprocess recent data for prediction
data.fillna(data.mean(numeric_only=True), inplace=True)
data['Previous_Lag'] = data['Previous_Price'].shift(1).bfill()
data['Rainfall_3m_avg'] = data['Rainfall'].rolling(window=3, min_periods=1).mean()
data['GDP_Growth_diff'] = data['GDP_Growth'].diff().bfill()
data['Demand_Trend'] = data['Demand_Index'].diff().bfill()
data['Temperature_3m_avg'] = data['Temperature'].rolling(window=3, min_periods=1).mean()
data['TransportCost_3m_avg'] = data['Transport_Cost'].rolling(window=3, min_periods=1).mean()
data['Rainfall_Demand'] = data['Rainfall'] * data['Demand_Index']
data['Temp_Crop'] = data['Temperature'] * data['Crop_Yield']
data['Rainfall_Temp'] = data['Rainfall'] * data['Temperature']
data['Yield_Demand'] = data['Crop_Yield'] * data['Demand_Index']
data.dropna(inplace=True)

# Out-of-sample residuals from time-ordered cross-validation, used for an
# empirical 95% prediction interval (replaces an earlier placeholder "confidence" score)
history = data.sort_values(['Year', 'Month', 'Day'])
X_hist, y_hist = history.drop(columns=['Food_Price']), history['Food_Price']
residuals = []
for train_idx, test_idx in TimeSeriesSplit(n_splits=5).split(X_hist):
    fold_model = clone(model).fit(X_hist.iloc[train_idx], y_hist.iloc[train_idx])
    residuals.extend(y_hist.iloc[test_idx] - fold_model.predict(X_hist.iloc[test_idx]))
lower_offset, upper_offset = np.percentile(residuals, [2.5, 97.5])

# Select 5 food types only
selected_food_types = data['Food_Type'].unique()[:5]
data = data[data['Food_Type'].isin(selected_food_types)]

# Get last row for each Food_Type
latest_data = data.sort_values(['Food_Type', 'Year', 'Month', 'Day']).groupby('Food_Type').tail(1)

# Predict for 3 future days per type
predictions = []
for i in range(3):
    temp = latest_data.copy()
    temp['Day'] += (i + 1)
    temp['Day'] = temp['Day'].apply(lambda d: min(d, 28))
    preds = model.predict(temp.drop(columns=['Food_Price']))
    for ft, val in zip(temp['Food_Type'], preds):
        predictions.append({"Day+": i+1, "Food_Type": ft, "Predicted_Food_Price": round(val, 2)})

# Output predictions
pred_df = pd.DataFrame(predictions)
pred_df['Lower_95'] = (pred_df['Predicted_Food_Price'] + lower_offset).round(2)
pred_df['Upper_95'] = (pred_df['Predicted_Food_Price'] + upper_offset).round(2)
print("\n 3-Day Forecast for Selected Food Types (with 95% prediction interval):")
print(pred_df)
print(f"\n Interval based on {len(residuals)} out-of-sample residuals "
      f"from 5-fold time-series cross-validation.")
