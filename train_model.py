import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


print("Loading dataset...")

df = pd.read_csv("smart_irrigation_dataset_2000_records.csv")

print("Dataset loaded successfully!")
print("Dataset Shape:", df.shape)

print("\nColumns in dataset:")
print(df.columns)

target_column = "Irrigation_Required"

X = df.drop(target_column, axis=1)
y = df[target_column]

if "Date" in X.columns:
    X = X.drop("Date", axis=1)

X = pd.get_dummies(X)

print("\nFeatures prepared successfully!")
print("Final feature shape:", X.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Data split completed!")


model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

print("Model training completed!")

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print("\nModel Accuracy:", accuracy)
print("\nClassification Report:\n", report)
print("\nConfusion Matrix:\n", cm)

joblib.dump(model, "irrigation_model.pkl")
print("\nModel saved as irrigation_model.pkl")

joblib.dump(X.columns, "model_columns.pkl")
print("Model columns saved as model_columns.pkl")

with open("model_metrics.txt", "w") as f:
    f.write("SMART IRRIGATION MODEL METRICS\n")
    f.write("=================================\n\n")
    f.write(f"Accuracy: {accuracy}\n\n")
    f.write("Classification Report:\n")
    f.write(report)
    f.write("\nConfusion Matrix:\n")
    f.write(str(cm))

print("Metrics saved as model_metrics.txt")

print("\n EVERYTHING COMPLETED SUCCESSFULLY!")