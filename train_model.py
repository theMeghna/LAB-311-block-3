# train_model.py

# Import required libraries
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

# Step 1: Load dataset
iris = load_iris()
X = iris.data
y = iris.target

# Convert to DataFrame (optional but good practice)
df = pd.DataFrame(X, columns=iris.feature_names)
df['target'] = y

# Step 2: Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    df.drop('target', axis=1),
    df['target'],
    test_size=0.2,
    random_state=42
)

# Step 3: Train model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Step 4: Predictions
y_pred = model.predict(X_test)

# Step 5: Evaluate
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy:.2f}")

# Step 6: Save model
joblib.dump(model, "iris_model.pkl")
print("Model saved as iris_model.pkl")