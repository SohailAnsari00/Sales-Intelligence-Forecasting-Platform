
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.inspection import permutation_importance
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBRegressor

from sqlalchemy import create_engine
from dotenv import load_dotenv


# ==========================================
# 1. DATABASE CONNECTION
# ==========================================

load_dotenv()

DB_USER = os.getenv("DB_USER")
DB_PASSWORD = os.getenv("DB_PASSWORD")
DB_HOST = os.getenv("DB_HOST")
DB_PORT = os.getenv("DB_PORT", "3306")
DB_NAME = os.getenv("DB_NAME")

connection_string = (
    f"mysql+pymysql://{DB_USER}:{DB_PASSWORD}"
    f"@{DB_HOST}:{DB_PORT}/{DB_NAME}"
)

engine = create_engine(connection_string)

print("MySQL database connection configured successfully.")


# ==========================================
# 2. LOAD MONTHLY SALES DATA
# ==========================================

query = """
SELECT
    Year,
    Month,
    SUM(Revenue) AS Monthly_Revenue
FROM sales_transactions
GROUP BY Year, Month
ORDER BY Year, Month;
"""

df = pd.read_sql(query, engine)

print("\nMonthly Sales Data Loaded Successfully")
print(df.head())

print("\nDataset Information:")
df.info()

print("\nTotal Monthly Records:", len(df))


# ==========================================
# 3. DATE PREPARATION
# ==========================================

df["Date"] = pd.to_datetime(
    df["Year"].astype(str)
    + "-"
    + df["Month"].astype(str)
    + "-01"
)

df = df.sort_values("Date").reset_index(drop=True)

print("\nDate Range:")
print("Start Date:", df["Date"].min())
print("End Date:", df["Date"].max())


# ==========================================
# 4. CHECK MISSING MONTHS
# ==========================================

expected_dates = pd.date_range(
    start=df["Date"].min(),
    end=df["Date"].max(),
    freq="MS"
)

missing_dates = expected_dates.difference(df["Date"])

if len(missing_dates) == 0:
    print("\nNo missing months found.")
else:
    print("\nMissing months detected:")
    print(missing_dates)



# ==========================================
# 5. MONTHLY REVENUE TREND
# ==========================================

print("\nMonthly Revenue Summary:")

print(
    df[["Date", "Monthly_Revenue"]].to_string(index=False)
)

# Calculate month-to-month revenue change
df["Revenue_Change"] = df["Monthly_Revenue"].diff()

df["Revenue_Growth_Pct"] = (
    df["Monthly_Revenue"].pct_change() * 100
)

# Identify incomplete months
df["Is_Partial_Month"] = False

# December 2011 contains data only up to December 9
partial_month = (
    (df["Date"].dt.year == 2011) &
    (df["Date"].dt.month == 12)
)

df.loc[partial_month, "Is_Partial_Month"] = True

# Exclude incomplete month from growth comparison
df.loc[partial_month, "Revenue_Change"] = np.nan
df.loc[partial_month, "Revenue_Growth_Pct"] = np.nan

print("\nRevenue Growth Analysis:")

print(
    df[[
        "Date",
        "Monthly_Revenue",
        "Revenue_Change",
        "Revenue_Growth_Pct",
        "Is_Partial_Month"
    ]].to_string(index=False)
)



# ==========================================
# 6. VISUALIZE REVENUE TREND
# ==========================================

plt.figure(figsize=(12, 6))

plt.plot(
    df["Date"],
    df["Monthly_Revenue"],
    marker="o",
    linewidth=2,
    label="Monthly Revenue"
)

plt.title("Monthly Sales Revenue Trend")
plt.xlabel("Month")
plt.ylabel("Revenue")
plt.xticks(rotation=45)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.show()


print("\nTrend Analysis Completed.")

# ==========================================
# 7. FEATURE ENGINEERING
# ==========================================

# Create a sequential time index
df["Time_Index"] = np.arange(len(df))

# Extract month number
df["Month_Number"] = df["Date"].dt.month

# Previous month's revenue
df["Lag_1"] = df["Monthly_Revenue"].shift(1)

# Revenue from two months ago
df["Lag_2"] = df["Monthly_Revenue"].shift(2)

# Average revenue of previous 3 months
df["Rolling_Mean_3"] = (
    df["Monthly_Revenue"]
    .shift(1)
    .rolling(window=3)
    .mean()
)

print("\nFeature Engineering Results:")

print(
    df[
        [
            "Date",
            "Monthly_Revenue",
            "Time_Index",
            "Month_Number",
            "Lag_1",
            "Lag_2",
            "Rolling_Mean_3"
        ]
    ].to_string(index=False)
)

print("\nMissing Values:")
print(df.isnull().sum())

# ==========================================
# 8. PREPARE MODELING DATA
# ==========================================

# Select input features
features = [
    "Time_Index",
    "Month_Number",
    "Lag_1",
    "Lag_2",
    "Rolling_Mean_3"
]

# Remove rows with missing feature values
model_df = df.dropna(subset=features).copy()

# Input variables
X = model_df[features]

# Target variable
y = model_df["Monthly_Revenue"]

print("\nModeling Dataset Created")

print("Original Records:", len(df))
print("Usable Records:", len(model_df))

print("\nInput Features:")
print(X.head())

print("\nTarget Variable:")
print(y.head())

# ==========================================
# 9. TIME-BASED TRAIN TEST SPLIT
# ==========================================

# Reserve the last 3 months for testing
split_index = len(model_df) - 3

# Training data
X_train = X.iloc[:split_index]
y_train = y.iloc[:split_index]

# Testing data
X_test = X.iloc[split_index:]
y_test = y.iloc[split_index:]

print("\nTime-Based Train Test Split Completed")

print("\nTraining Period:")
print(model_df["Date"].iloc[:split_index])

print("\nTesting Period:")
print(model_df["Date"].iloc[split_index:])

print("\nDataset Shapes:")
print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)


# ==========================================
# PREPARE BASELINE MODEL DATA
# ==========================================

# Exclude incomplete December 2011
baseline_df = df[
    df["Date"] < pd.Timestamp("2011-12-01")
].copy()

# Select Time_Index as input feature
X_baseline = baseline_df[["Time_Index"]]
y_baseline = baseline_df["Monthly_Revenue"]

# Time-based train/test split
split_index = len(baseline_df) - 3

X_train = X_baseline.iloc[:split_index]
X_test = X_baseline.iloc[split_index:]

y_train = y_baseline.iloc[:split_index]
y_test = y_baseline.iloc[split_index:]

print("Baseline dataset prepared successfully.")
print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# ==========================================
# 11. TRAIN BASELINE MODEL
# ==========================================


model = LinearRegression()

model.fit(X_train, y_train)

print("\nLinear Regression Model Trained Successfully!")

# Generate predictions for test data
y_pred = model.predict(X_test)

# Compare actual and predicted revenue
results = pd.DataFrame({
    "Date": baseline_df["Date"].iloc[split_index:].values,
    "Actual_Revenue": y_test.values,
    "Predicted_Revenue": y_pred
})

print("\nActual vs Predicted Revenue:")
print(results.to_string(index=False))

# ==========================================
# 12. MODEL EVALUATION
# ==========================================

# Calculate evaluation metrics
mae = mean_absolute_error(y_test, y_pred)

rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print("\nModel Evaluation Results")

print(f"MAE:  {mae:.2f}")
print(f"RMSE: {rmse:.2f}")

# ==========================================
# 13. ACTUAL VS PREDICTED VISUALIZATION
# ==========================================

test_dates = baseline_df["Date"].iloc[split_index:]

plt.figure(figsize=(10, 5))

plt.plot(
    test_dates,
    y_test.values,
    marker="o",
    linewidth=2,
    label="Actual Revenue"
)

plt.plot(
    test_dates,
    y_pred,
    marker="o",
    linestyle="--",
    linewidth=2,
    label="Predicted Revenue"
)

plt.title("Linear Regression: Actual vs Predicted Revenue")
plt.xlabel("Month")
plt.ylabel("Revenue")
plt.xticks(rotation=45)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.show()

# ==========================================
# 14. NAIVE FORECAST COMPARISON
# ==========================================

# Use previous month's actual revenue as prediction
naive_predictions = np.repeat(
    y_train.iloc[-1],
    len(y_test)
)

# Evaluate Naive Forecast
naive_mae = mean_absolute_error(y_test, naive_predictions)

naive_rmse = np.sqrt(
    mean_squared_error(y_test, naive_predictions)
)

# Display comparison
comparison = pd.DataFrame({
    "Model": ["Linear Regression", "Naive Forecast"],
    "MAE": [mae, naive_mae],
    "RMSE": [rmse, naive_rmse]
})

print("\nModel Performance Comparison:")
print(comparison.to_string(index=False))

# ==========================================
# 15. LOAD DAILY SALES DATA
# ==========================================

daily_query = """
SELECT
    DATE(Invoice_Date) AS Sales_Date,
    SUM(Revenue) AS Daily_Revenue
FROM sales_transactions
GROUP BY DATE(Invoice_Date)
ORDER BY DATE(Invoice_Date);
"""

daily_df = pd.read_sql(daily_query, engine)

# Convert date column
daily_df["Sales_Date"] = pd.to_datetime(
    daily_df["Sales_Date"]
)

# Sort chronologically
daily_df = daily_df.sort_values(
    "Sales_Date"
).reset_index(drop=True)

print("\nDaily Sales Data Loaded Successfully")

print("\nFirst 5 Records:")
print(daily_df.head())

print("\nLast 5 Records:")
print(daily_df.tail())

print("\nDaily Dataset Information:")
daily_df.info()

print("\nTotal Transaction Days:", len(daily_df))

print("Start Date:", daily_df["Sales_Date"].min())
print("End Date:", daily_df["Sales_Date"].max())

# ==========================================
# 16. CHECK MISSING CALENDAR DAYS
# ==========================================

# Generate a complete daily calendar
expected_dates = pd.date_range(
    start=daily_df["Sales_Date"].min(),
    end=daily_df["Sales_Date"].max(),
    freq="D"
)

# Identify dates without recorded sales
missing_dates = expected_dates.difference(
    daily_df["Sales_Date"]
)

print("\nDaily Data Validation")

print("Expected Calendar Days:", len(expected_dates))
print("Days with Recorded Sales:", len(daily_df))
print("Missing Calendar Days:", len(missing_dates))

print("\nFirst 20 Missing Dates:")
print(missing_dates[:20])

# Check which weekdays are missing
missing_weekdays = pd.Series(
    missing_dates.day_name()
).value_counts()

print("\nMissing Dates by Weekday:")
print(missing_weekdays)

# ==========================================
# 17. DAILY CALENDAR AUDIT
# ==========================================

# Create complete calendar
calendar_df = pd.DataFrame({
    "Sales_Date": expected_dates
})

# Merge actual revenue with complete calendar
calendar_df = calendar_df.merge(
    daily_df,
    on="Sales_Date",
    how="left"
)

# Identify weekdays
calendar_df["Weekday"] = (
    calendar_df["Sales_Date"].dt.day_name()
)

# Check whether transactions exist
calendar_df["Has_Transactions"] = (
    calendar_df["Daily_Revenue"].notna()
)

# Weekday ordering
weekday_order = [
    "Monday", "Tuesday", "Wednesday",
    "Thursday", "Friday", "Saturday", "Sunday"
]

calendar_df["Weekday"] = pd.Categorical(
    calendar_df["Weekday"],
    categories=weekday_order,
    ordered=True
)

# Summarize daily activity
weekday_summary = (
    calendar_df.groupby("Weekday", observed=False)
    .agg(
        Calendar_Days=("Sales_Date", "size"),
        Days_With_Sales=("Daily_Revenue", "count"),
        No_Transaction_Days=("Daily_Revenue",
                             lambda x: x.isna().sum()),
        Average_Revenue=("Daily_Revenue", "mean")
    )
)

print("\nWeekday Activity Summary:")
print(weekday_summary)

# Inspect missing dates excluding Saturdays
other_missing_dates = calendar_df[
    (calendar_df["Daily_Revenue"].isna()) &
    (calendar_df["Sales_Date"].dt.dayofweek != 5)
]

print("\nMissing Dates Other Than Saturday:")
print(other_missing_dates["Sales_Date"].to_string(index=False))

# ==========================================
# 18. CREATE DAILY CALENDAR
# ==========================================

daily_calendar_df = calendar_df[
    ["Sales_Date", "Daily_Revenue"]
].copy()

daily_calendar_df["Day_Number"] = (
    daily_calendar_df["Sales_Date"].dt.dayofweek
)

daily_calendar_df["Day_of_Week"] = (
    daily_calendar_df["Sales_Date"].dt.day_name()
)

daily_calendar_df["Month_Number"] = (
    daily_calendar_df["Sales_Date"].dt.month
)

# Saturday is a confirmed weekly closure
daily_calendar_df["Is_Closed"] = (
    daily_calendar_df["Day_Number"] == 5
)

daily_calendar_df["Is_Saturday"] = (
    daily_calendar_df["Is_Closed"].astype(int)
)

# Assign zero revenue only to confirmed closed days
daily_calendar_df.loc[
    daily_calendar_df["Is_Closed"],
    "Daily_Revenue"
] = 0

print("\nDaily Calendar Prepared")
print("Total Days:", len(daily_calendar_df))
print("Closed Saturdays:", daily_calendar_df["Is_Closed"].sum())
print("Unknown Weekdays:",
      daily_calendar_df["Daily_Revenue"].isna().sum())


# ==========================================
# 19. VALIDATE COMPLETE DATASET
# ==========================================

print("\nComplete Daily Dataset Created")

print("\nFirst 10 Records:")
print(daily_calendar_df.head(10))

print("\nDataset Information:")
daily_calendar_df.info()

print("\nTotal Calendar Days:", len(daily_calendar_df))

print("Missing Revenue Values:",
      daily_calendar_df["Daily_Revenue"].isnull().sum())

print("Zero Revenue Days:",
      (daily_calendar_df["Daily_Revenue"] == 0).sum())

print("Original Daily Revenue Total:",
      daily_df["Daily_Revenue"].sum())

print("Complete Daily Revenue Total:",
      daily_calendar_df["Daily_Revenue"].sum())

print("\nDaily Dataset Preparation Completed.")


# ==========================================
# 20. DAILY FEATURE ENGINEERING
# ==========================================

# Sequential time index
daily_calendar_df["Time_Index"] = np.arange(
    len(daily_calendar_df)
)

# Weekly cyclical features
daily_calendar_df["Weekday_Sin"] = np.sin(
    2 * np.pi * daily_calendar_df["Day_Number"] / 7
)

daily_calendar_df["Weekday_Cos"] = np.cos(
    2 * np.pi * daily_calendar_df["Day_Number"] / 7
)

# Monthly cyclical features
daily_calendar_df["Month_Sin"] = np.sin(
    2 * np.pi * (daily_calendar_df["Month_Number"] - 1) / 12
)

daily_calendar_df["Month_Cos"] = np.cos(
    2 * np.pi * (daily_calendar_df["Month_Number"] - 1) / 12
)

# Previous day's revenue
daily_calendar_df["Lag_1"] = (
    daily_calendar_df["Daily_Revenue"].shift(1)
)

# Revenue seven days ago
daily_calendar_df["Lag_7"] = (
    daily_calendar_df["Daily_Revenue"].shift(7)
)

# Previous seven days' average revenue
daily_calendar_df["Rolling_Mean_7"] = (
    daily_calendar_df["Daily_Revenue"]
    .shift(1)
    .rolling(window=7, min_periods=7)
    .mean()
)


# ==========================================
# DISPLAY FEATURE ENGINEERING RESULTS
# ==========================================

print("\nDaily Feature Engineering Results:")

print(
    daily_calendar_df[
        [
            "Sales_Date",
            "Daily_Revenue",
            "Time_Index",
            "Weekday_Sin",
            "Weekday_Cos",
            "Month_Sin",
            "Month_Cos",
            "Lag_1",
            "Lag_7",
            "Rolling_Mean_7"
        ]
    ].head(12).to_string(index=False)
)

print("\nMissing Values:")
print(daily_calendar_df.isnull().sum())

print("\nDaily Feature Engineering Completed.")

# ==========================================
# 21. PREPARE DAILY MODELING DATA
# ==========================================

# Select model input features
daily_features = [
    "Time_Index",
    "Weekday_Sin",
    "Weekday_Cos",
    "Month_Sin",
    "Month_Cos",
    "Is_Saturday",
    "Lag_1",
    "Lag_7",
    "Rolling_Mean_7"
]

# Remove rows containing missing feature values
daily_model_df = daily_calendar_df.dropna(
    subset=daily_features + ["Daily_Revenue"]
).copy()

daily_X = daily_model_df[daily_features]
daily_y = daily_model_df["Daily_Revenue"]

print("\nDaily Modeling Dataset Created")
print("Usable Records:", len(daily_model_df))
print("Unknown Revenue Days Excluded:",
      daily_calendar_df["Daily_Revenue"].isna().sum())


# ==========================================
# DISPLAY MODELING DATA
# ==========================================

print("\nDaily Modeling Dataset Created")

print("Original Records:", len(daily_calendar_df))
print("Usable Records:", len(daily_model_df))

print("\nInput Features:")
print(daily_X.head())

print("\nTarget Variable:")
print(daily_y.head())

print("\nDataset Shape:")
print("X:", daily_X.shape)
print("y:", daily_y.shape)

# ==========================================
# 22. DAILY TRAIN TEST SPLIT
# ==========================================

# Use first 80% for training
daily_split_index = int(len(daily_model_df) * 0.80)

# Training data
daily_X_train = daily_X.iloc[:daily_split_index]
daily_y_train = daily_y.iloc[:daily_split_index]

# Testing data
daily_X_test = daily_X.iloc[daily_split_index:]
daily_y_test = daily_y.iloc[daily_split_index:]

print("\nDaily Train Test Split Completed")

print("Training Records:", len(daily_X_train))
print("Testing Records:", len(daily_X_test))

print("\nTraining Period:")
print(daily_model_df["Sales_Date"].iloc[0])
print(daily_model_df["Sales_Date"].iloc[daily_split_index - 1])

print("\nTesting Period:")
print(daily_model_df["Sales_Date"].iloc[daily_split_index])
print(daily_model_df["Sales_Date"].iloc[-1])

# ==========================================
# 23. TRAIN DAILY LINEAR REGRESSION
# ==========================================

# Initialize model
daily_lr_model = LinearRegression()

# Train model
daily_lr_model.fit(
    daily_X_train,
    daily_y_train
)

print("\nDaily Linear Regression Model Trained Successfully!")

# Generate predictions
daily_lr_predictions = daily_lr_model.predict(
    daily_X_test
)

# Compare actual and predicted revenue
daily_lr_results = pd.DataFrame({
    "Date": daily_model_df["Sales_Date"].iloc[
        daily_split_index:
    ].values,

    "Actual_Revenue": daily_y_test.values,

    "Predicted_Revenue": daily_lr_predictions
})

print("\nActual vs Predicted Daily Revenue:")
print(daily_lr_results.head(15).to_string(index=False))

# ==========================================
# 24. DAILY LINEAR REGRESSION EVALUATION
# ==========================================

# Calculate MAE
daily_lr_mae = mean_absolute_error(
    daily_y_test,
    daily_lr_predictions
)

# Calculate RMSE
daily_lr_rmse = np.sqrt(
    mean_squared_error(
        daily_y_test,
        daily_lr_predictions
    )
)

print("\nDaily Linear Regression Evaluation")

print(f"MAE:  {daily_lr_mae:.2f}")
print(f"RMSE: {daily_lr_rmse:.2f}")

# ==========================================
# 25. DAILY NAIVE FORECAST COMPARISON
# ==========================================

# Previous day's actual revenue
daily_naive_predictions = (
    daily_X_test["Lag_1"].to_numpy()
)

# Same weekday's revenue from previous week
daily_seasonal_predictions = (
    daily_X_test["Lag_7"].to_numpy()
)


# Evaluate Previous-Day Naive
naive_mae = mean_absolute_error(
    daily_y_test,
    daily_naive_predictions
)

naive_rmse = np.sqrt(
    mean_squared_error(
        daily_y_test,
        daily_naive_predictions
    )
)


# Evaluate Previous-Week Seasonal Naive
seasonal_mae = mean_absolute_error(
    daily_y_test,
    daily_seasonal_predictions
)

seasonal_rmse = np.sqrt(
    mean_squared_error(
        daily_y_test,
        daily_seasonal_predictions
    )
)


# Compare all three models
daily_comparison = pd.DataFrame({
    "Model": [
        "Linear Regression",
        "Previous-Day Naive",
        "Previous-Week Seasonal Naive"
    ],
    "MAE": [
        daily_lr_mae,
        naive_mae,
        seasonal_mae
    ],
    "RMSE": [
        daily_lr_rmse,
        naive_rmse,
        seasonal_rmse
    ]
})

print("\nDaily Forecasting Benchmark Comparison:")
print(daily_comparison.to_string(index=False))

# ==========================================
# 26. TRAIN RANDOM FOREST MODEL
# ==========================================

# Initialize Random Forest
daily_rf_model = RandomForestRegressor(
    n_estimators=300,
    max_depth=6,
    min_samples_split=5,
    min_samples_leaf=3,
    random_state=42,
    n_jobs=-1
)

# Train the model
daily_rf_model.fit(
    daily_X_train,
    daily_y_train
)

print("\nRandom Forest Model Trained Successfully!")

# Generate predictions
daily_rf_predictions = daily_rf_model.predict(
    daily_X_test
)


# ==========================================
# 27. RANDOM FOREST EVALUATION
# ==========================================

daily_rf_mae = mean_absolute_error(
    daily_y_test,
    daily_rf_predictions
)

daily_rf_rmse = np.sqrt(
    mean_squared_error(
        daily_y_test,
        daily_rf_predictions
    )
)

print("\nRandom Forest Evaluation Results")

print(f"MAE:  {daily_rf_mae:.2f}")
print(f"RMSE: {daily_rf_rmse:.2f}")


# ==========================================
# 28. UPDATE MODEL COMPARISON
# ==========================================

rf_result = pd.DataFrame({
    "Model": ["Random Forest"],
    "MAE": [daily_rf_mae],
    "RMSE": [daily_rf_rmse]
})

daily_comparison = pd.concat(
    [daily_comparison, rf_result],
    ignore_index=True
)

print("\nUpdated Forecasting Leaderboard:")

print(
    daily_comparison.sort_values("MAE").to_string(index=False)
)

# ==========================================
# 29. TRAIN XGBOOST MODEL
# ==========================================

# Initialize XGBoost
daily_xgb_model = XGBRegressor(
    n_estimators=400,
    learning_rate=0.03,
    max_depth=2,
    min_child_weight=5,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=5,
    random_state=42,
    n_jobs=-1,
    objective="reg:squarederror",
    tree_method="hist"
)

# Train model
daily_xgb_model.fit(
    daily_X_train,
    daily_y_train
)

print("\nXGBoost Model Trained Successfully!")

# Generate predictions
daily_xgb_predictions = daily_xgb_model.predict(
    daily_X_test
)

# ==========================================
# 30. XGBOOST EVALUATION
# ==========================================

daily_xgb_mae = mean_absolute_error(
    daily_y_test,
    daily_xgb_predictions
)

daily_xgb_rmse = np.sqrt(
    mean_squared_error(
        daily_y_test,
        daily_xgb_predictions
    )
)

print("\nXGBoost Evaluation Results")

print(f"MAE:  {daily_xgb_mae:.2f}")
print(f"RMSE: {daily_xgb_rmse:.2f}")

# ==========================================
# 31. FINAL MODEL COMPARISON
# ==========================================

xgb_result = pd.DataFrame({
    "Model": ["XGBoost"],
    "MAE": [daily_xgb_mae],
    "RMSE": [daily_xgb_rmse]
})

daily_comparison = pd.concat(
    [daily_comparison, xgb_result],
    ignore_index=True
)

print("\nUpdated Forecasting Leaderboard:")

print(
    daily_comparison
    .sort_values("MAE")
    .to_string(index=False)
)

# ==========================================
# 32. FEATURE IMPORTANCE ANALYSIS
# ==========================================

models = {
    "Random Forest": daily_rf_model,
    "XGBoost": daily_xgb_model,
    "Linear Regression": daily_lr_model
}

importance_results = []

for model_name, model in models.items():

    importance = permutation_importance(
        model,
        daily_X_test,
        daily_y_test,
        scoring="neg_mean_absolute_error",
        n_repeats=10,
        random_state=42,
        n_jobs=-1
    )

    feature_importance = pd.DataFrame({
        "Feature": daily_features,
        "Importance": importance.importances_mean,
        "Std": importance.importances_std
    })

    feature_importance["Model"] = model_name

    importance_results.append(feature_importance)


# Combine results
importance_df = pd.concat(
    importance_results,
    ignore_index=True
)

# Display importance for each model
for model_name in models.keys():

    print(f"\n{model_name} - Feature Importance")

    model_importance = (
        importance_df[
            importance_df["Model"] == model_name
        ]
        .sort_values("Importance", ascending=False)
    )

    print(model_importance.to_string(index=False))


# ==========================================
# 33. PREDICTION ERROR ANALYSIS
# ==========================================

# Create test results dataframe
error_df = pd.DataFrame({
    "Date": daily_model_df["Sales_Date"].iloc[
        daily_split_index:
    ].values,

    "Actual_Revenue": daily_y_test.values,

    "Linear_Regression": daily_lr_predictions,
    "Random_Forest": daily_rf_predictions,
    "XGBoost": daily_xgb_predictions
})

# Extract weekday
error_df["Weekday"] = error_df["Date"].dt.day_name()

# Calculate absolute prediction errors
for model_name in [
    "Linear_Regression",
    "Random_Forest",
    "XGBoost"
]:
    error_df[f"{model_name}_Error"] = (
        error_df["Actual_Revenue"] -
        error_df[model_name]
    ).abs()


# ==========================================
# 34. WEEKDAY-WISE MODEL PERFORMANCE
# ==========================================

weekday_error_summary = (
    error_df.groupby("Weekday")
    .agg(
        Test_Days=("Date", "count"),

        Average_Actual_Revenue=(
            "Actual_Revenue", "mean"
        ),

        LR_MAE=("Linear_Regression_Error", "mean"),

        RF_MAE=("Random_Forest_Error", "mean"),

        XGB_MAE=("XGBoost_Error", "mean")
    )
)

weekday_order = [
    "Monday", "Tuesday", "Wednesday",
    "Thursday", "Friday", "Saturday", "Sunday"
]

weekday_error_summary = weekday_error_summary.reindex(
    weekday_order
)

print("\nWeekday-wise Model Performance:")
print(weekday_error_summary.to_string())


# ==========================================
# 35. SATURDAY PREDICTION ANALYSIS
# ==========================================

saturday_results = error_df[
    error_df["Weekday"] == "Saturday"
]

print("\nSaturday Prediction Results:")

print(
    saturday_results[
        [
            "Date",
            "Actual_Revenue",
            "Linear_Regression",
            "Random_Forest",
            "XGBoost"
        ]
    ].to_string(index=False)
)


# ==========================================
# 36. SATURDAY VS OTHER DAYS EVALUATION
# ==========================================

# Identify Saturdays
error_df["Day_Type"] = np.where(
    error_df["Weekday"] == "Saturday",
    "Saturday",
    "Other Days"
)

# Define model predictions
prediction_columns = {
    "Linear Regression": "Linear_Regression",
    "Random Forest": "Random_Forest",
    "XGBoost": "XGBoost"
}

comparison_results = []

# Evaluate each model separately
for day_type, group in error_df.groupby("Day_Type"):

    for model_name, prediction_column in prediction_columns.items():

        actual = group["Actual_Revenue"]
        predicted = group[prediction_column]

        mae = mean_absolute_error(actual, predicted)

        rmse = np.sqrt(
            mean_squared_error(actual, predicted)
        )

        comparison_results.append({
            "Day_Type": day_type,
            "Model": model_name,
            "Test_Days": len(group),
            "MAE": mae,
            "RMSE": rmse
        })


# Create comparison dataframe
day_type_comparison = pd.DataFrame(comparison_results)

print("\nSaturday vs Other Days Model Comparison:")

print(
    day_type_comparison
    .sort_values(["Day_Type", "MAE"])
    .to_string(index=False)
)

# ==========================================
# 37. TIME SERIES CROSS-VALIDATION
# ==========================================

# Create time series cross-validator
tscv = TimeSeriesSplit(
    n_splits=5,
    test_size=30
)

cv_results = []

# Run five validation folds
for fold, (train_idx, test_idx) in enumerate(
    tscv.split(daily_X), start=1
):

    X_train_cv = daily_X.iloc[train_idx]
    X_test_cv = daily_X.iloc[test_idx]

    y_train_cv = daily_y.iloc[train_idx]
    y_test_cv = daily_y.iloc[test_idx]

    # Initialize fresh models for each fold
    models = {
        "Linear Regression": LinearRegression(),

        "Random Forest": RandomForestRegressor(
            n_estimators=300,
            max_depth=6,
            min_samples_split=5,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=-1
        ),

        "XGBoost": XGBRegressor(
            n_estimators=400,
            learning_rate=0.03,
            max_depth=2,
            min_child_weight=5,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=5,
            random_state=42,
            n_jobs=-1,
            objective="reg:squarederror",
            tree_method="hist"
        )
    }

    predictions = {}

    # Train and predict using each ML model
    for model_name, model in models.items():

        model.fit(X_train_cv, y_train_cv)

        predictions[model_name] = model.predict(
            X_test_cv
        )

    # Naive forecasting benchmarks
    predictions["Previous-Day Naive"] = (
        X_test_cv["Lag_1"].to_numpy()
    )

    predictions["Previous-Week Seasonal Naive"] = (
        X_test_cv["Lag_7"].to_numpy()
    )

    # Evaluate all models
    for model_name, y_pred_cv in predictions.items():

        fold_mae = mean_absolute_error(
            y_test_cv,
            y_pred_cv
        )

        fold_rmse = np.sqrt(
            mean_squared_error(
                y_test_cv,
                y_pred_cv
            )
        )

        cv_results.append({
            "Fold": fold,
            "Model": model_name,
            "MAE": fold_mae,
            "RMSE": fold_rmse
        })


# ==========================================
# 38. CROSS-VALIDATION RESULTS
# ==========================================

cv_results_df = pd.DataFrame(cv_results)

print("\nIndividual Fold Results:")
print(cv_results_df.to_string(index=False))


# Calculate average performance
cv_summary = (
    cv_results_df.groupby("Model")
    .agg(
        Mean_MAE=("MAE", "mean"),
        Std_MAE=("MAE", "std"),
        Mean_RMSE=("RMSE", "mean"),
        Std_RMSE=("RMSE", "std")
    )
    .sort_values("Mean_MAE")
)

print("\nTime Series Cross-Validation Summary:")
print(cv_summary.to_string())

# ==========================================
# 40. TRAIN FINAL RANDOM FOREST MODEL
# ==========================================

# Initialize final model
final_rf_model = RandomForestRegressor(
    n_estimators=300,
    max_depth=6,
    min_samples_split=5,
    min_samples_leaf=3,
    random_state=42,
    n_jobs=-1
)

# Train using complete available dataset
final_rf_model.fit(
    daily_X,
    daily_y
)

print("\nFinal Random Forest Model Trained Successfully!")

print("Training Records:", len(daily_X))
print("Number of Features:", len(daily_features))
print("Last Historical Date:", daily_model_df["Sales_Date"].max())

# ==========================================
# 41. RECURSIVE DAILY FORECASTING
# ==========================================

FORECAST_DAYS = 30

history = daily_calendar_df["Daily_Revenue"].tolist()
last_date = daily_calendar_df["Sales_Date"].max()

# Ensure the latest 7 days have known revenue
if pd.isna(history[-7:]).any():
    raise ValueError("Latest 7 days contain unknown revenue values.")

forecast_records = []
diagnostic_records = []

for step in range(1, FORECAST_DAYS + 1):

    future_date = last_date + pd.Timedelta(days=step)
    weekday = future_date.dayofweek
    month_number = future_date.month

    lag_1 = history[-1]
    lag_7 = history[-7]
    rolling_mean_7 = np.mean(history[-7:])

    # Saturdays are always closed
    if weekday == 5:
        prediction = 0.0

    else:
        future_features = pd.DataFrame([{
            "Time_Index": len(history),
            "Weekday_Sin": np.sin(2 * np.pi * weekday / 7),
            "Weekday_Cos": np.cos(2 * np.pi * weekday / 7),
            "Month_Sin": np.sin(2 * np.pi * (month_number - 1) / 12),
            "Month_Cos": np.cos(2 * np.pi * (month_number - 1) / 12),
            "Is_Saturday": 0,
            "Lag_1": lag_1,
            "Lag_7": lag_7,
            "Rolling_Mean_7": rolling_mean_7
        }])[daily_features]

        prediction = max(
            0.0,
            float(final_rf_model.predict(future_features)[0])
        )

    forecast_records.append({
        "Sales_Date": future_date,
        "Forecasted_Revenue": prediction,
        "Day_of_Week": future_date.day_name(),
        "Month_Number": month_number,
        "Is_Closed": weekday == 5
    })

    diagnostic_records.append({
        "Date": future_date,
        "Weekday": future_date.day_name(),
        "Lag_1": lag_1,
        "Lag_7": lag_7,
        "Rolling_Mean_7": rolling_mean_7,
        "Predicted_Revenue": prediction
    })

    # Feed prediction into the next forecast
    history.append(prediction)


forecast_df = pd.DataFrame(forecast_records)
diagnostic_df = pd.DataFrame(diagnostic_records)

print("\n30-Day Forecast Generated Successfully")
print(forecast_df.head(10).to_string(index=False))


# ==========================================
# 42. DISPLAY FORECAST RESULTS
# ==========================================

print("\nDaily Revenue Forecast Generated Successfully!")

print("\nFirst 10 Future Predictions:")

print(
    forecast_df.head(10).to_string(index=False)
)

print("\nForecast Period:")
print("Start Date:", forecast_df["Sales_Date"].min())
print("End Date:", forecast_df["Sales_Date"].max())

print("\nForecast Summary:")
print("Total Forecasted Revenue:",
      forecast_df["Forecasted_Revenue"].sum())

print("Average Daily Forecast:",
      forecast_df["Forecasted_Revenue"].mean())

# ==========================================
# 44. HISTORICAL VS FORECAST VISUALIZATION
# ==========================================

plt.figure(figsize=(14, 6))

# Historical revenue
plt.plot(
    daily_calendar_df["Sales_Date"],
    daily_calendar_df["Daily_Revenue"],
    label="Historical Revenue",
    linewidth=1.5
)

# Future forecast
plt.plot(
    forecast_df["Sales_Date"],
    forecast_df["Forecasted_Revenue"],
    label="Forecasted Revenue",
    linestyle="--",
    linewidth=2
)

# Mark forecast starting point
plt.axvline(
    x=forecast_df["Sales_Date"].min(),
    linestyle=":",
    label="Forecast Start"
)

plt.title("Daily Sales Revenue: Historical vs Forecast")
plt.xlabel("Date")
plt.ylabel("Revenue")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# ==========================================
# 45. FORECAST SANITY CHECK
# ==========================================

historical_average = daily_calendar_df[
    "Daily_Revenue"
].mean()

historical_sales_day_average = daily_calendar_df.loc[
    daily_calendar_df["Daily_Revenue"] > 0,
    "Daily_Revenue"
].mean()

forecast_average = forecast_df[
    "Forecasted_Revenue"
].mean()

print("\nFORECAST SANITY CHECK")

print(f"Historical Daily Average: ₹{historical_average:,.2f}")

print(
    f"Historical Sales-Day Average: "
    f"₹{historical_sales_day_average:,.2f}"
)

print(f"Forecast Daily Average: ₹{forecast_average:,.2f}")

print(
    f"Forecast Total Revenue: "
    f"₹{forecast_df['Forecasted_Revenue'].sum():,.2f}"
)

print(
    f"Forecast vs Historical Average: "
    f"{forecast_average / historical_average:.2f}x"
)


# ==========================================
# 46. FORECAST INFLATION DIAGNOSTICS
# ==========================================

# Historical average revenue by weekday
historical_weekday = (
    daily_calendar_df.groupby("Day_of_Week")["Daily_Revenue"]
    .mean()
)

# Forecast average revenue by weekday
forecast_weekday = (
    forecast_df.groupby("Day_of_Week")["Forecasted_Revenue"]
    .mean()
)

# Compare both datasets
weekday_comparison = pd.DataFrame({
    "Historical_Average": historical_weekday,
    "Forecast_Average": forecast_weekday
})

weekday_comparison["Forecast_Ratio"] = (
    weekday_comparison["Forecast_Average"] /
    weekday_comparison["Historical_Average"].replace(0, np.nan)
)

print("\nHISTORICAL VS FORECAST WEEKDAY COMPARISON")

print(weekday_comparison.round(2).to_string())


# Last 30 historical days
last_30_average = daily_calendar_df[
    "Daily_Revenue"
].tail(30).mean()

print("\nRECENT HISTORICAL PERFORMANCE")

print(f"Last 30 Days Average: ₹{last_30_average:,.2f}")

print(
    f"Future 30 Days Average: "
    f"₹{forecast_average:,.2f}"
)

print(
    f"Forecast Increase vs Last 30 Days: "
    f"{((forecast_average / last_30_average) - 1) * 100:.2f}%"
)


# ==========================================
# 47. BUSINESS CALENDAR AND REVENUE AUDIT
# ==========================================

print("\nBUSINESS CALENDAR AUDIT")

# Count zero-revenue days by weekday
calendar_audit = (
    daily_calendar_df.groupby("Day_of_Week")
    .agg(
        Total_Days=("Sales_Date", "count"),
        Zero_Revenue_Days=(
            "Daily_Revenue",
            lambda x: (x == 0).sum()
        ),
        Unknown_Revenue_Days=(
            "Daily_Revenue",
            lambda x: x.isna().sum()
        ),
        Average_Revenue=("Daily_Revenue", "mean"),
        Total_Revenue=("Daily_Revenue", "sum")
    )
)

print("\nWeekday Summary:")
print(calendar_audit.to_string())

# Check actual transaction dates by weekday
print("\nRecorded Transaction Days:")
print(
    calendar_df.groupby("Weekday", observed=False)
    ["Has_Transactions"]
    .sum()
)

# Check unusually high revenue days
print("\nTop 15 Revenue Days:")

print(
    daily_calendar_df.nlargest(
        15, "Daily_Revenue"
    )[["Sales_Date", "Day_of_Week", "Daily_Revenue"]]
    .to_string(index=False)
)

# ==========================================
# 48. 30-DAY ROLLING-ORIGIN BACKTEST
# ==========================================

print("\n30-DAY ROLLING-ORIGIN BACKTEST")

FORECAST_HORIZON = 30
MIN_TRAIN_DAYS = 180
STEP_SIZE = 30

backtest_results = []

for train_end in range(
    MIN_TRAIN_DAYS,
    len(daily_calendar_df) - FORECAST_HORIZON + 1,
    STEP_SIZE
):

    train_calendar = daily_calendar_df.iloc[:train_end].copy()

    actual_future = daily_calendar_df.iloc[
        train_end:train_end + FORECAST_HORIZON
    ].copy()

    # Use only rows with known targets and features
    train_model = train_calendar.dropna(
        subset=daily_features + ["Daily_Revenue"]
    )

    history = train_calendar["Daily_Revenue"].tolist()

    if pd.isna(history[-7:]).any():
        continue

    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=6,
        min_samples_split=5,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1
    )

    model.fit(
        train_model[daily_features],
        train_model["Daily_Revenue"]
    )

    predictions = []

    for _, row in actual_future.iterrows():

        date = row["Sales_Date"]
        weekday = date.dayofweek

        if weekday == 5:
            prediction = 0.0

        else:
            features = pd.DataFrame([{
                "Time_Index": len(history),
                "Weekday_Sin": np.sin(2 * np.pi * weekday / 7),
                "Weekday_Cos": np.cos(2 * np.pi * weekday / 7),
                "Month_Sin": np.sin(2 * np.pi * (date.month - 1) / 12),
                "Month_Cos": np.cos(2 * np.pi * (date.month - 1) / 12),
                "Is_Saturday": 0,
                "Lag_1": history[-1],
                "Lag_7": history[-7],
                "Rolling_Mean_7": np.mean(history[-7:])
            }])[daily_features]

            prediction = max(
                0.0,
                float(model.predict(features)[0])
            )

        predictions.append(prediction)
        history.append(prediction)

    # Evaluate only known actual revenue
    actual = actual_future["Daily_Revenue"].to_numpy()
    predicted = np.array(predictions)

    valid = ~np.isnan(actual)

    backtest_results.append({
        "Train_End_Date": train_calendar.iloc[-1]["Sales_Date"],
        "Forecast_Start_Date": actual_future.iloc[0]["Sales_Date"],
        "Forecast_End_Date": actual_future.iloc[-1]["Sales_Date"],
        "Evaluated_Days": int(valid.sum()),
        "MAE": mean_absolute_error(actual[valid], predicted[valid]),
        "RMSE": np.sqrt(
            mean_squared_error(actual[valid], predicted[valid])
        ),
        "Actual_Total": actual[valid].sum(),
        "Predicted_Total": predicted[valid].sum()
    })

backtest_df = pd.DataFrame(backtest_results)

print("\n30-Day Backtest Results:")
print(
    backtest_df[
        ["Evaluated_Days", "MAE", "RMSE",
         "Actual_Total", "Predicted_Total"]
    ].round(2).to_string(index=False)
)

print("\nOverall Backtest Summary:")
print(backtest_df[["MAE", "RMSE"]].mean().round(2))

print("\nNumber of Backtest Windows:", len(backtest_df))


# ==========================================
# 49. SEASONAL NAIVE BACKTEST COMPARISON
# ==========================================

print("\nSEASONAL NAIVE VS RANDOM FOREST")

baseline_results = []

for _, row in backtest_df.iterrows():

    start_idx = daily_calendar_df.index[
        daily_calendar_df["Sales_Date"] == row["Forecast_Start_Date"]
    ][0]

    history = daily_calendar_df.iloc[
        :start_idx
    ]["Daily_Revenue"].tolist()

    actual = daily_calendar_df.iloc[
        start_idx:start_idx + FORECAST_HORIZON
    ]["Daily_Revenue"].to_numpy()

    if pd.isna(history[-7:]).any():
        continue

    predictions = []

    for day in range(FORECAST_HORIZON):

        date = daily_calendar_df.iloc[
            start_idx + day
        ]["Sales_Date"]

        prediction = (
            0.0 if date.dayofweek == 5
            else history[-7]
        )

        predictions.append(prediction)
        history.append(prediction)

    predicted = np.array(predictions)
    valid = ~np.isnan(actual)

    baseline_results.append({
        "Forecast_Start_Date": row["Forecast_Start_Date"],
        "Evaluated_Days": int(valid.sum()),
        "MAE": mean_absolute_error(actual[valid], predicted[valid]),
        "RMSE": np.sqrt(
            mean_squared_error(actual[valid], predicted[valid])
        ),
        "Actual_Total": actual[valid].sum(),
        "Predicted_Total": predicted[valid].sum()
    })

seasonal_naive_df = pd.DataFrame(baseline_results)

print("\nSeasonal Naive Results:")
print(
    seasonal_naive_df[
        ["Evaluated_Days", "MAE", "RMSE",
         "Actual_Total", "Predicted_Total"]
    ].round(2).to_string(index=False)
)

model_comparison_30d = pd.DataFrame({
    "Model": ["Random Forest", "Seasonal Naive"],
    "Mean_MAE": [
        backtest_df["MAE"].mean(),
        seasonal_naive_df["MAE"].mean()
    ],
    "Mean_RMSE": [
        backtest_df["RMSE"].mean(),
        seasonal_naive_df["RMSE"].mean()
    ]
})

print("\nFINAL 30-DAY MODEL COMPARISON:")
print(
    model_comparison_30d
    .sort_values("Mean_MAE")
    .round(2)
    .to_string(index=False)
)


# ==========================================
# 50. EXPORT PROJECT DATA FOR POWER BI
# ==========================================

output_dir = os.path.join("data", "processed")
os.makedirs(output_dir, exist_ok=True)

export_tables = {
    # Daily Forecasting
    "daily_forecast.csv": forecast_df,
    "daily_model_comparison.csv": daily_comparison,
    "daily_prediction_errors.csv": error_df,
    "daily_lr_results.csv": daily_lr_results,

    # Model Analysis
    "feature_importance.csv": importance_df,
    "weekday_performance.csv": weekday_error_summary.reset_index(),
    "weekday_comparison.csv": weekday_comparison,
    "day_type_comparison.csv": day_type_comparison,
    "saturday_results.csv": saturday_results,

    # Cross Validation
    "cross_validation_results.csv": cv_results_df,
    "cross_validation_summary.csv": cv_summary.reset_index(),

    # Historical Data and Diagnostics
    "historical_daily_revenue.csv": daily_calendar_df,
    "forecast_diagnostics.csv": diagnostic_df,
    "business_calendar_audit.csv": calendar_audit.reset_index(),

    # Monthly Analysis
    "monthly_sales_analysis.csv": df,
    "monthly_model_comparison.csv": comparison,
    "monthly_actual_vs_predicted.csv": results
}

# Include backtesting results if those sections exist
for name in ["backtest_df", "seasonal_naive_df", "model_comparison_30d"]:
    if name in globals():
        export_tables[f"{name}.csv"] = globals()[name]

# Export all CSV files
for filename, data in export_tables.items():
    data.to_csv(
        os.path.join(output_dir, filename),
        index=False
    )

print("\nCSV EXPORT COMPLETED")
print("Export Location:", output_dir)

for filename in export_tables:
    print("Exported:", filename)

print("\nTotal CSV Files Exported:", len(export_tables))