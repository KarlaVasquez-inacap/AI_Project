# recommendation_system.py
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

# Dataset de ejemplo (puedes cambiarlo por pd.read_csv("products.csv") si subes el CSV)
data = pd.DataFrame({
    "feature1": [1.0, 1.2, 0.8, 5.0, 5.2, 4.9, 2.5, 2.7, 6.0, 6.1],
    "feature2": [2.0, 1.9, 2.1, 6.0, 5.8, 6.1, 3.0, 3.1, 7.0, 6.9],
    "feature3": [3.0, 3.1, 2.9, 7.0, 7.2, 6.8, 4.0, 3.9, 8.0, 8.1],
    "label": ["A", "A", "A", "B", "B", "B", "A", "A", "B", "B"],
})

features = data[["feature1", "feature2", "feature3"]]
labels = data["label"]

X_train, X_test, y_train, y_test = train_test_split(
    features, labels, test_size=0.2, random_state=42
)

model = KNeighborsClassifier(n_neighbors=3)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy * 100:.2f}%")


def recommend(product_features):
    prediction = model.predict([product_features])
    return prediction[0]


example_product = [1.0, 2.0, 3.0]
recommended_product = recommend(example_product)
print(f"Recommended Product: {recommended_product}")
