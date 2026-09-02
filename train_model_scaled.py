import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import joblib

DATA_FILE = r"C:\Users\cse\final project\processed\combined_sample.csv"

df = pd.read_csv(DATA_FILE)
feature_cols = [c for c in df.columns if c not in ["label", "source_file"]]

benign_df = df[df["label"] == "benign"]
attack_df = df[df["label"] == "attack"]

X_train, X_test_benign = train_test_split(
    benign_df[feature_cols], test_size=0.3, random_state=42
)
X_test_attack = attack_df[feature_cols].sample(n=min(5000, len(attack_df)), random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_benign_scaled = scaler.transform(X_test_benign)
X_test_attack_scaled = scaler.transform(X_test_attack)

model = IsolationForest(n_estimators=200, contamination=0.05, max_samples=256, random_state=42)
model.fit(X_train_scaled)

pred_benign = model.predict(X_test_benign_scaled)
pred_attack = model.predict(X_test_attack_scaled)

fp_rate = (pred_benign == -1).mean() * 100
tp_rate = (pred_attack == -1).mean() * 100

print(f"False positive rate: {fp_rate:.2f}%")
print(f"True positive rate: {tp_rate:.2f}%")

joblib.dump(model, r"C:\Users\cse\final project\processed\anomaly_model_scaled.pkl")
joblib.dump(scaler, r"C:\Users\cse\final project\processed\scaler.pkl")