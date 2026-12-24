# Import required libraries
import numpy as np
import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    KFold,
    cross_val_score
)
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
# Step 1: Create a sample dataset
data = {
    'Study_Hours': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'Attendance': [60, 65, 70, 75, 80, 85, 90, 92, 95, 98],
    'Marks': [35, 40, 45, 50, 55, 65, 70, 80, 85, 95]
}
# Convert dataset into DataFrame
df = pd.DataFrame(data)
print("Original Dataset:")
print(df)
# Step 2: Separate input features and target
X = df[['Study_Hours', 'Attendance']]
y = df['Marks']
# Step 3: Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)
print("\nTraining Data:")
print(X_train)
print("\nTesting Data:")
print(X_test)
print("\nTraining Size:", len(X_train))
print("Testing Size:", len(X_test))
# Step 4: Create a Linear Regression model
model = LinearRegression()
# Train the model using training data
model.fit(X_train, y_train)
# Step 5: Predict values using testing data
y_pred = model.predict(X_test)
print("\nActual Marks:")
print(y_test.values)
print("\nPredicted Marks:")
print(np.round(y_pred, 2))
# Step 6: Evaluate the model
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print("\nModel Evaluation:")
print("Mean Squared Error:", round(mse, 2))
print("R2 Score:", round(r2, 2))
# Step 7: Apply K-Fold Cross-Validation
kf = KFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(
    model,
    X,
    y,
    cv=kf,
    scoring='r2'
)
print("\nCross-Validation Scores:")
print(cv_scores)
# Step 8: Calculate average cross-validation score
print("\nAverage Cross-Validation Score:",
      round(np.mean(cv_scores), 2))
print("\nProgram Executed Successfully!")
