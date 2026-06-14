import pandas as pd
import numpy as np
import joblib   
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_squared_error,
    r2_score,
    mean_absolute_error
)

# Load dataset
df = pd.read_csv("data\\preprocessed_crop_data.csv")

# One-hot encoding
df = pd.get_dummies(
    df,
    columns=["crop", "season", "state"],
    drop_first=True
)

# Target
y = np.log1p(df["yield"])

# Features
X = df.drop(
    columns=[
        "yield",
        "production"
    ]
)

print("Features:", X.shape)
print("Target:", y.shape)

# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train
model = DecisionTreeRegressor(
    random_state=42
)
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

# Evaluate
mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

# print("\nResults")
# print("MAE:", mae)
# print("MSE:", mse)
# print("R2:", r2)

# #test the overfitting by training a decision tree model
# print("Training R2:", model.score(X_train, y_train))
# print("Testing R2:", model.score(X_test, y_test))

#save the trained model
# joblib.dump(model, "model\\crop_yield_model.pkl")
# print("\nModel saved successfully!")

joblib.dump(X.columns.tolist(), "model\\feature_columns.pkl")   