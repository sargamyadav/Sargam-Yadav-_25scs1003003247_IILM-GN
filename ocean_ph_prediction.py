import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

data = {
    'pH': [8.1, 8.05, 8.0, 7.95, 7.9, 7.85, 7.8, 7.75, 7.7, 7.65],
    'CO2': [300, 315, 330, 350, 370, 390, 410, 430, 450, 470],
    'Temperature': [15, 15.2, 15.5, 15.7, 16, 16.3, 16.5, 16.7, 17, 17.1]
}

df = pd.DataFrame(data)

df = df.dropna()
df = df.drop_duplicates()

X = df[['CO2', 'Temperature']]
y = df['pH']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

mse = mean_squared_error(y_test, y_pred) 
r2 = r2_score(y_test, y_pred)

print("Model Testing Results:")
print("Mean Squared Error:", mse)
print("R² Score:", r2)

new_CO2 = 400
new_temp = 16.2

new_data = np.array([[new_CO2, new_temp]])
predicted_pH = model.predict(new_data)

print("\nPredicted Future Ocean pH Level:")
print("For CO2 =", new_CO2, "and Temperature =", new_temp)
print("Predicted pH =", predicted_pH[0])