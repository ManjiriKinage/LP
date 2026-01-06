import numpy as np
from sklearn.linear_model import LinearRegression

# Data (hours studied vs marks)
hours = np.array([1, 2, 3, 4, 5]).reshape(-1, 1)
marks = np.array([50, 55, 65, 70, 75])

# Create model
model = LinearRegression()
# Train model
model.fit(hours, marks)

# Predict marks for 6 hours
predicted = model.predict([[6]])
print("Predicted marks for 6 hours:", predicted[0])

#Linear Regression is used to predict continuous
# values by establishing a linear relationship between variables.