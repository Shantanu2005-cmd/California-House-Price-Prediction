
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# 1. Load dataset
df = pd.read_csv("housing_data.csv")

print("Original dataset shape:", df.shape)

# 2. Define features and target
features = [
    "longitude",
    "latitude",
    "housing_median_age",
    "total_rooms",
    "total_bedrooms",
    "population",
    "households",
    "median_income"
]

target = "median_house_value"

# 3. Clean dataset
df = df.drop_duplicates().copy()

data = df[features + [target]].copy()

data = data.replace([np.inf, -np.inf], np.nan)
data = data.dropna(subset=[target])

X = data[features]
y = data[target]

print("Cleaned dataset shape:", data.shape)
print("Missing values:\n", X.isnull().sum())

# 4. Split dataset (80:20)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# 5. Create preprocessing + regression pipeline
model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("regressor", LinearRegression())
])

# 6. Train model
model.fit(X_train, y_train)

print("\nModel training completed!")

# 7. Evaluate model
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nMODEL PERFORMANCE")
print("-------------------------")
print(f"MAE  : ${mae:,.2f}")
print(f"MSE  : {mse:,.2f}")
print(f"RMSE : ${rmse:,.2f}")
print(f"R2   : {r2:.4f}")

# 8. Save trained model
joblib.dump(model, "model.pkl")

print("\nModel successfully saved as model.pkl")

# 9. Test one prediction
sample = X_test.iloc[[0]]
prediction = model.predict(sample)[0]

print("\nSample prediction:")
print(f"Predicted median house value: ${prediction:,.2f}")
print(f"Actual median house value: ${y_test.iloc[0]:,.2f}")
