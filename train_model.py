import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
# pyrefly: ignore [missing-import]
import joblib
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, "processed", "combined_sample.csv")
MODEL_OUT = os.path.join(BASE_DIR, "processed", "anomaly_model.pkl")

df = pd.read_csv(DATA_FILE)
print("Loaded shape:", df.shape)
print(df["label"].value_counts())

feature_cols = [c for c in df.columns if c not in ["label", "source_file"]]

benign_df = df[df["label"] == "benign"]
attack_df = df[df["label"] == "attack"]

X_train, X_test_benign = train_test_split(
    benign_df[feature_cols], test_size=0.3, random_state=42
)

X_test_attack = attack_df[feature_cols].sample(
    n=min(5000, len(attack_df)), random_state=42
)

model = IsolationForest(n_estimators=100, contamination=0.05, random_state=42)
model.fit(X_train)

pred_benign = model.predict(X_test_benign)
pred_attack = model.predict(X_test_attack)

fp_rate = (pred_benign == -1).mean() * 100
tp_rate = (pred_attack == -1).mean() * 100

print(f"\nFalse positive rate (benign flagged as anomaly): {fp_rate:.2f}%")
print(f"True positive rate (attack flagged as anomaly): {tp_rate:.2f}%")

joblib.dump(model, MODEL_OUT)
print(f"\nModel saved to {MODEL_OUT}")