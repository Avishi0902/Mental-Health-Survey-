import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures

df = pd.read_csv('MentalHealthSurvey .csv')
df = df.drop(df.columns[0], axis=1)
print(df.columns)
#eda
df.info()

print(df.describe())

print(df.isnull().sum())

print(df.duplicated().sum())

df = df.select_dtypes(include='number')

# mean 
print("\n MEAN")
print(df.mean())

#median
print("\n MEDIAN")
print(df.median())

#mode
print("\n MODE")
print(df.mode().iloc[0])

#varience
print("\n VARIANCE ")
print(df.var())

#Standard Deviation
print("\nSTANDARD DEVIATION")
print(df.std())

# heatmap of all features (co relation)
numeric_df = df.select_dtypes(include=np.number)
plt.figure(figsize=(12, 8))
sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()


# Linear Regression 
df.columns = df.columns.str.strip()

X = df[['age']]  # Changed feature to 'age'
y = df['depression']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

print("\n--- Linear Regression Results ---")
print("Coefficient (Slope):", model.coef_[0])
print("Intercept:", model.intercept_)
print("Predicted Depression Values:", y_pred)

# Plotting
plt.figure(figsize=(8,6))
plt.scatter(X, y, color='blue', label='Actual Data')
plt.plot(X, model.predict(X), color='red', label='Regression Line')
plt.xlabel('Age')
plt.ylabel('Depression')
plt.title('Linear Regression: Depression vs Age')
plt.legend()
plt.grid(True)
plt.show()

# Prediction
new_age = [[20]]  
predicted_dep = model.predict(new_age)
print("\nPredicted Depression for Age 20:", predicted_dep[0])

# User input
try:
    age = int(input("\nEnter Age (integer): "))
    prediction = model.predict([[age]])
    print("Predicted Depression Level:", prediction[0])
except ValueError:
    print("Please enter a valid integer for age.")
