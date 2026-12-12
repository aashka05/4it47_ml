import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

data = {
    'Study_Hours': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'Marks': [25, 30, 35, 45, 50, 55, 65, 70, 80, 90]
}

df = pd.DataFrame(data)
X = df[['Study_Hours']].values
y = df['Marks'].values

# Calculate mean
x_mean = np.mean(X)
y_mean = np.mean(y)

# Calculate slope
numerator = np.sum((X.flatten() - x_mean) * (y - y_mean))
denominator = np.sum((X.flatten() - x_mean) ** 2)

b1 = numerator / denominator
# Calculate intercept
b0 = y_mean - b1 * x_mean

# Predict values
y_pred_scratch = b0 + b1 * X.flatten()

print("Slope:", b1)
print("Intercept:", b0)
print("Predicted Values:", y_pred_scratch)



from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Create model
model = LinearRegression()

# Train model
model.fit(X, y)

# Predict values
y_pred_sklearn = model.predict(X)

print("Slope:", model.coef_[0])
print("Intercept:", model.intercept_)
print("Predicted Values:", y_pred_sklearn)

# Function to calculate metrics
def evaluate(y, y_pred):
    mae = mean_absolute_error(y, y_pred)
    mse = mean_squared_error(y, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y, y_pred)

    return [mae, mse, rmse, r2]

# Evaluate both models
scratch_metrics = evaluate(y, y_pred_scratch)
sklearn_metrics = evaluate(y, y_pred_sklearn)

# Comparison table
comparison = pd.DataFrame({
    'Metric': ['MAE', 'MSE', 'RMSE', 'R2 Score'],
    'From Scratch': scratch_metrics,
    'Scikit-learn': sklearn_metrics
})

print(comparison)