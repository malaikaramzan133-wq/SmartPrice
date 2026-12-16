
# ==========================================
# SMARTPRICE - DEEP LEARNING DEMAND MODEL
# ==========================================

# Step 1: Import libraries

import pandas as pd
import numpy as np
import tensorflow as tf
import joblib
import os

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Step 2: Set random seeds

np.random.seed(42)
tf.random.set_seed(42)

# Step 3: Load dataset

data = pd.read_csv("data/demand_forecasting_data.csv")

print("Dataset loaded successfully!")
print("Original dataset shape:", data.shape)

# Step 4: Handle missing values

data["Marketing_Campaign"] = data["Marketing_Campaign"].fillna("No Campaign")

# Step 5: Prepare date features

data["Date"] = pd.to_datetime(data["Date"])

data["Month"] = data["Date"].dt.month
data["Day"] = data["Date"].dt.day
data["DayOfWeek"] = data["Date"].dt.dayofweek

# Sort records by date

data = data.sort_values("Date")

# Step 6: Select input features

features = [
    "Base_Sales",
    "Marketing_Effect",
    "Seasonal_Trend",
    "Seasonal_Effect",
    "Discount",
    "Competitor_Price",
    "Stock_Availability",
    "Public_Holiday",
    "Product_ID",
    "Marketing_Campaign",
    "Month",
    "Day",
    "DayOfWeek"
]

X = data[features]
y = data["Demand"]

# Step 7: Divide data chronologically

split_index = int(len(data) * 0.80)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# Step 8: Identify numerical and categorical columns

numeric_features = [
    "Base_Sales",
    "Marketing_Effect",
    "Seasonal_Effect",
    "Discount",
    "Competitor_Price",
    "Stock_Availability",
    "Month",
    "Day",
    "DayOfWeek"
]

categorical_features = [
    "Seasonal_Trend",
    "Public_Holiday",
    "Product_ID",
    "Marketing_Campaign"
]

# Step 9: Prepare preprocessing

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", StandardScaler(), numeric_features),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ]
)

X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

# Convert data into arrays

X_train_processed = X_train_processed.astype("float32")
X_test_processed = X_test_processed.astype("float32")

# Step 10: Prepare target values

y_train_log = np.log1p(y_train)
y_test_log = np.log1p(y_test)

# Step 11: Build Deep Learning model

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(X_train_processed.shape[1],)),

    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dense(32, activation="relu"),
    tf.keras.layers.Dense(16, activation="relu"),

    tf.keras.layers.Dense(1)
])

# Step 12: Compile model

model.compile(
    optimizer="adam",
    loss="mse",
    metrics=["mae"]
)

# Step 13: Train model

print("\nTraining Deep Learning Model...")

history = model.fit(
    X_train_processed,
    y_train_log,
    epochs=30,
    batch_size=32,
    validation_split=0.2,
    verbose=1
)

# Step 14: Make predictions

predictions_log = model.predict(X_test_processed)

predictions = np.expm1(predictions_log).flatten()

# Step 15: Evaluate model

mae = mean_absolute_error(y_test, predictions)

rmse = np.sqrt(mean_squared_error(y_test, predictions))

r2 = r2_score(y_test, predictions)

print("\n========== MODEL RESULTS ==========")

print("MAE:", mae)
print("RMSE:", rmse)
print("R2 Score:", r2)

# Step 16: Save trained model

os.makedirs("models", exist_ok=True)

model.save("models/demand_model.keras")

joblib.dump(
    preprocessor,
    "models/demand_preprocessor.pkl"
)

print("\nModel saved successfully!")
print("Saved files:")
print("models/demand_model.keras")
print("models/demand_preprocessor.pkl")

