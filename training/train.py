import pandas as pd
import joblib
import json
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
DATA_PATH = Path("data/raw/iris.csv")
ARTIFACTS_DIR = Path("artifacts")
# Create artifacts folder if it does not exist
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
# 1. Load dataset
df = pd.read_csv(DATA_PATH)
# 2. Separate features and target
X = df.drop(columns=["target", "species"])
y = df["target"]
# 3. Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.20,random_state=42,stratify=y)
# 4. Create and train Random Forest model
model = RandomForestClassifier(n_estimators=100,random_state=42)
model.fit(X_train, y_train)
# 5. Make predictions
y_pred = model.predict(X_test)
# 6. Evaluate model
accuracy = accuracy_score(y_test, y_pred)
print("Model Training Completed")
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))
print("Accuracy:", accuracy)
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["setosa", "versicolor", "virginica"]))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
# 7. Save trained model
joblib.dump(model, ARTIFACTS_DIR / "model.joblib")
# 8. Save evaluation metrics
metrics = {
    "accuracy": accuracy,
    "training_samples": len(X_train),
    "testing_samples": len(X_test)
}
with open(ARTIFACTS_DIR / "metrics.json", "w") as file:
    json.dump(metrics, file, indent=4)
print("\nModel and metrics saved successfully.")
