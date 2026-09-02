import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import joblib

DATA_FILE = r"C:\Users\cse\final project\processed\combined_sample.csv"
MODEL_OUT = r"C:\Users\cse\final project\processed\rf_model_v2.pkl"

df = pd.read_csv(DATA_FILE)
print("Loaded shape:", df.shape)

feature_cols = [c for c in df.columns if c not in ["label", "source_file", "binary_label"]]
df["binary_label"] = (df["label"] == "attack").astype(int)

# Extract device number from source_file (e.g. "1.gafgyt.tcp.csv" -> device 1)
df["device_id"] = df["source_file"].str.split(".").str[0]

devices = sorted(df["device_id"].unique(), key=lambda x: int(x))
print("Devices found:", devices)

# Hold out 2-3 devices entirely for testing (never seen in training)
test_devices = devices[-2:]
train_devices = devices[:-2]
print("Train devices:", train_devices)
print("Test devices (held out):", test_devices)

train_df = df[df["device_id"].isin(train_devices)]
test_df = df[df["device_id"].isin(test_devices)]

X_train, y_train = train_df[feature_cols], train_df["binary_label"]
X_test, y_test = test_df[feature_cols], test_df["binary_label"]

rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)

y_pred = rf.predict(X_test)
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["benign", "attack"]))

# 1. Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
cm_df = pd.DataFrame(
    cm,
    index=["benign", "attack"],
    columns=["benign", "attack"]
)
print("\nConfusion Matrix:")
print(cm_df)

# 2. Top 15 Feature Importances
feature_importance_df = pd.DataFrame({
    "Feature": feature_cols,
    "Importance": rf.feature_importances_
}).sort_values(by="Importance", ascending=False).reset_index(drop=True)

print("\nTop 15 Most Important Features:")
print(feature_importance_df.head(15).to_string(index=False))

# 3. Accuracy on Benign and Attack test rows separately
test_benign_mask = (y_test.values == 0)
test_attack_mask = (y_test.values == 1)

benign_accuracy = (y_pred[test_benign_mask] == y_test.values[test_benign_mask]).mean() * 100
attack_accuracy = (y_pred[test_attack_mask] == y_test.values[test_attack_mask]).mean() * 100

print("\nSubset Evaluation on Held-out Devices:")
print(f"Benign Accuracy: {benign_accuracy:.2f}% ({test_benign_mask.sum()} samples)")
print(f"Attack Accuracy: {attack_accuracy:.2f}% ({test_attack_mask.sum()} samples)")

joblib.dump(rf, MODEL_OUT)
print(f"\nModel saved to {MODEL_OUT}")
