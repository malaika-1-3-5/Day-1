# Importing dependencies
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Import dataset
# x = number of hours studied
# y = pass(1) or fail(0)
x = np.array([[1], [2], [3], [4], [5], [6], [7], [8], [9], [10]])
y = np.array([[0], [0], [0], [0], [1], [1], [1], [1], [1], [1]])
# print(x)

# split the data into train and test
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state = 42)
# print the split data
print("x_train")
print(x_train)
print("x_test")
print(x_test)
print("y_train")
print(y_train)
print("y_test")
print(y_test)

# Train
model=LogisticRegression()
model.fit(x_train, y_train)

# Testing phase
y_pred = model.predict(x_test)

print(f"Actual labels: {y_test}")
print(f"Predicted labels: {y_pred}")

# Accuracy
print(f"Accuracy: {accuracy_score(y_test, y_pred)}")

# Make predictions on unseen data
hours = np.array([[7.5], [3.9], [50], [1]])
hours_pred = model.predict(hours)

for h, r in zip(hours, hours_pred):
    print(f"If you study for {h} hours: {"pass" if r==1 else "fail"}")