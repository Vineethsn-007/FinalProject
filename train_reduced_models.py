import os
import json
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import classification_report

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, "processed", "combined_sample.csv")
PROCESSED_DIR = os.path.join(BASE_DIR, "processed")
RF_MODEL_OUT = os.path.join(PROCESSED_DIR, "rf_model_reduced.pkl")
ANOMALY_MODEL_OUT = os.path.join(PROCESSED_DIR, "anomaly_model_reduced.pkl")
FEATURE_LIST_OUT = os.path.join(PROCESSED_DIR, "reduced_feature_list.json")

os.makedirs(PROCESSED_DIR, exist_ok=True)

# 1. Load dataset
print(f"Loading dataset from {DATA_FILE}...")
df = pd.read_csv(DATA_FILE)
print("Loaded shape:", df.shape)

# 2. Define fixed list of 15 feature columns
REDUCED_FEATURES = [
    "H_L0.1_weight", "HH_jit_L0.1_mean", "HH_jit_L0.01_mean", "MI_dir_L0.1_weight",
    "H_L0.01_weight", "MI_dir_L0.01_weight", "H_L1_weight", "HH_jit_L5_mean",
    "HH_jit_L1_mean", "HpHp_L0.01_weight", "MI_dir_L1_weight", "HH_jit_L3_mean",
    "HpHp_L0.1_weight", "H_L3_weight", "MI_dir_L3_weight"
]

# 3. Verify columns exist
found_features = [c for c in REDUCED_FEATURES if c in df.columns]
missing_features = [c for c in REDUCED_FEATURES if c not in df.columns]

if missing_features:
    print(f"WARNING: The following reduced features were not found in the dataset: {missing_features}")
else:
    print(f"All {len(REDUCED_FEATURES)} reduced features successfully verified.")

# 4. Create device_id and binary_label
binary_label = (df["label"] == "attack").astype(int)
device_id = df["source_file"].str.split(".").str[0]
df = df.assign(binary_label=binary_label, device_id=device_id)

# 5. Train / Test Device split (train on devices 1-7, test on devices 8-9)
devices = sorted(df["device_id"].unique(), key=lambda x: int(x))
test_devices = devices[-2:]
train_devices = devices[:-2]
print("Devices found:", devices)
print("Train devices:", train_devices)
print("Test devices (held out):", test_devices)

train_df = df[df["device_id"].isin(train_devices)]
test_df = df[df["device_id"].isin(test_devices)]

X_train, y_train = train_df[found_features], train_df["binary_label"]
X_test, y_test = test_df[found_features], test_df["binary_label"]

# 6. Train Random Forest Classifier
print("\n" + "="*70)
print("TRAINING REDUCED RANDOM FOREST CLASSIFIER")
print("="*70)
rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)

y_pred_rf = rf.predict(X_test)
print("\nRandom Forest Classification Report (Held-out Test Devices):")
print(classification_report(y_test, y_pred_rf, target_names=["benign", "attack"]))

# 7. Train Isolation Forest
print("="*70)
print("TRAINING REDUCED ISOLATION FOREST")
print("="*70)
# Train on only benign rows from train devices
train_benign_df = train_df[train_df["label"] == "benign"]
X_train_iforest = train_benign_df[found_features]

iforest = IsolationForest(n_estimators=200, contamination=0.05, random_state=42)
iforest.fit(X_train_iforest)

# Evaluate on held-out benign and attack rows
test_benign_df = test_df[test_df["label"] == "benign"]
test_attack_df = test_df[test_df["label"] == "attack"]

X_test_benign = test_benign_df[found_features]
X_test_attack_sample = test_attack_df[found_features].sample(
    n=min(5000, len(test_attack_df)), random_state=42
)

pred_benign = iforest.predict(X_test_benign)
pred_attack = iforest.predict(X_test_attack_sample)

fp_rate = (pred_benign == -1).mean() * 100
tp_rate = (pred_attack == -1).mean() * 100

print(f"\nIsolation Forest Evaluation on Held-out Devices:")
print(f"False positive rate (benign flagged as anomaly): {fp_rate:.2f}% ({len(X_test_benign)} benign test rows)")
print(f"True positive rate (attack flagged as anomaly)  : {tp_rate:.2f}% ({len(X_test_attack_sample)} sampled attack rows)")

# 8. Save models
joblib.dump(rf, RF_MODEL_OUT)
print(f"\nRandom Forest model saved to: {RF_MODEL_OUT}")

joblib.dump(iforest, ANOMALY_MODEL_OUT)
print(f"Isolation Forest model saved to: {ANOMALY_MODEL_OUT}")

# 9. Save exact list of feature names to JSON
with open(FEATURE_LIST_OUT, "w") as f:
    json.dump(found_features, f, indent=4)
print(f"Reduced feature list ({len(found_features)} features) saved to: {FEATURE_LIST_OUT}")
