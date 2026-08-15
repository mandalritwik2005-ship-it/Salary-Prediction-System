import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# Load Dataset
df = pd.read_csv('/content/Salary Data.csv')   # Change file name if needed

# Display Dataset Information
print(df.head())
print(df.tail())
print(df.info())
print(df.describe())

print("\nMissing Values")
print(df.isnull().sum())

print("\nDuplicate Rows")
print(df.duplicated().sum())

# Remove missing values
df.dropna(inplace=True)

# Convert categorical columns into numeric
df = pd.get_dummies(df, columns=['Gender', 'Education Level', 'Job Title'], drop_first=True)

# Features and Target
X = df.drop('Salary', axis=1)
y = df['Salary']

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Create Model
model = LinearRegression()

# Train Model
model.fit(X_train, y_train)

# Predict Salary
predictions = model.predict(X_test)

# Model Evaluation
print("="*40)
print("R2 Score :", r2_score(y_test, predictions))
print("MAE      :", mean_absolute_error(y_test, predictions))
print("MSE      :", mean_squared_error(y_test, predictions))

# Show Actual vs Predicted Salary
result = pd.DataFrame({
    "Actual Salary": y_test.values,
    "Predicted Salary": predictions
})

print("\nPredicted Salaries")
print(result.head(10))

print("\nModel Trained Successfully!")

# Save Model
joblib.dump(model, "salary_prediction.pkl")
joblib.dump(X.columns.tolist(), "feature_columns.pkl")

print("Model Saved Successfully!")