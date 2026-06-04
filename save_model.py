import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# Load dataset
df = pd.read_csv("iris.csv")

X = df.drop(["Id", "Species"], axis=1)
y = df["Species"]

# Train model
model = RandomForestClassifier(random_state=42)

model.fit(X, y)

# Save model
joblib.dump(model, "iris_model.pkl")

print("Model saved successfully!")