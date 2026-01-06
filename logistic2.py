import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score

# Load dataset (from Kaggle)
df = pd.read_csv("student_marks.csv")

# Convert categorical output to numeric
le = LabelEncoder()
df['Result'] = le.fit_transform(df['Result'])  # Fail=0, Pass=1

# Input and output
X = df[['Marks']]
y = df['Result']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=0
)

# Train Logistic Regression model
model = LogisticRegression()
model.fit(X_train, y_train)

# Predict on test data
y_pred = model.predict(X_test)

# Accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))

# Predict for new marks
new_marks = [[28]]
prediction = model.predict(new_marks)
print("Prediction for 28 marks:", "Pass" if prediction[0] == 1 else "Fail")
