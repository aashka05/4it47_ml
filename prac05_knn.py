import numpy as np
import pandas as pd

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load Iris dataset
iris = load_iris()
X = iris.data
y = iris.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Euclidean distance
def euclidean_distance(a, b):
    return np.sqrt(np.sum((a - b) ** 2))


# KNN prediction function
def knn_predict(X_train, y_train, X_test, k=5):

    predictions = []

    for test_point in X_test:

        distances = []

        for i in range(len(X_train)):
            dist = euclidean_distance(test_point, X_train[i])
            distances.append((dist, y_train[i]))

        # Sort distances
        distances.sort(key=lambda x: x[0])

        # Select K nearest neighbors
        neighbors = distances[:k]

        # Get class labels
        labels = [label for dist, label in neighbors]

        # Majority voting
        prediction = max(set(labels), key=labels.count)

        predictions.append(prediction)

    return np.array(predictions)

# Predict using scratch implementation
y_pred_scratch = knn_predict(X_train, y_train, X_test, k=5)

print("Scratch Predictions:", y_pred_scratch)


# Create KNN model
model = KNeighborsClassifier(n_neighbors=5)
# Train model
model.fit(X_train, y_train)
# Predict class labels
y_pred_sklearn = model.predict(X_test)

print("Scikit-learn Predictions:", y_pred_sklearn)

result = pd.DataFrame({
    'Actual': y_test,
    'Scratch Prediction': y_pred_scratch,
    'Sklearn Prediction': y_pred_sklearn
})

print(result)


# Evaluate scratch implementation
print("KNN From Scratch")
print("Accuracy:", accuracy_score(y_test, y_pred_scratch))
print(classification_report(
    y_test, y_pred_scratch,
    target_names=iris.target_names
))

# Evaluate Scikit-learn implementation
print("KNN Using Scikit-learn")
print("Accuracy:", accuracy_score(y_test, y_pred_sklearn))
print(classification_report(
    y_test, y_pred_sklearn,
    target_names=iris.target_names
))