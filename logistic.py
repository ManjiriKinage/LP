
#Logistic Regression is used because it is 
# suitable for binary classification problems 
# and predicts the probability of class membership.
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Data
marks = np.array([5, 10, 15, 20, 25, 30, 35, 40, 45, 50]).reshape(-1, 1)
result = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    marks, result, test_size=0.2, random_state=0)

# Train model
model = LogisticRegression()
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))

# New prediction
new_marks = np.array([[28]])
print("Prediction for 28 marks:")
print("Pass" if model.predict(new_marks)[0] == 1 else "Fail")
