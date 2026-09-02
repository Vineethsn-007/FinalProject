import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, "processed", "combined_sample.csv")
MODEL_FILE = os.path.join(BASE_DIR, "processed", "rf_model_v2.pkl")
PROCESSED_DIR = os.path.join(BASE_DIR, "processed")
os.makedirs(PROCESSED_DIR, exist_ok=True)

# 1. Load trained Random Forest model
print(f"Loading model from {MODEL_FILE}...")
rf = joblib.load(MODEL_FILE)

# 2. Load dataset
print(f"Loading dataset from {DATA_FILE}...")
df = pd.read_csv(DATA_FILE)
print("Loaded shape:", df.shape)

# 3. Feature columns and train/test device split
feature_cols = [c for c in df.columns if c not in ["label", "source_file", "binary_label", "device_id"]]
binary_label = (df["label"] == "attack").astype(int)
device_id = df["source_file"].str.split(".").str[0]
df = df.assign(binary_label=binary_label, device_id=device_id)

devices = sorted(df["device_id"].unique(), key=lambda x: int(x))
test_devices = devices[-2:]
train_devices = devices[:-2]
print("Devices found:", devices)
print("Train devices:", train_devices)
print("Test devices (held out):", test_devices)

test_df = df[df["device_id"].isin(test_devices)]
print(f"Held-out test set size: {len(test_df)} rows")

# 6. Sample 200 rows from the held-out test set
sample_df = test_df.sample(n=200, random_state=42).copy()
X_sample = sample_df[feature_cols]
y_sample = sample_df["binary_label"]
preds_sample = rf.predict(X_sample)
print(f"Sampled {len(X_sample)} rows for SHAP explanation.")

# 5. TreeExplainer
print("\nInitializing shap.TreeExplainer on Random Forest model...")
explainer = shap.TreeExplainer(rf)

print("Computing SHAP values for the 200 sampled test rows...")
shap_explanation = explainer(X_sample)

# SHAP values for class 1 (attack)
if len(shap_explanation.shape) == 3:
    shap_attack_values = shap_explanation[:, :, 1]
else:
    shap_attack_values = shap_explanation

# 7. Generate and save two plots to processed folder
bar_plot_path = os.path.join(PROCESSED_DIR, "shap_summary_bar.png")
dot_plot_path = os.path.join(PROCESSED_DIR, "shap_summary_dot.png")

print(f"\nGenerating SHAP summary bar plot -> {bar_plot_path}...")
plt.figure(figsize=(10, 8))
shap.summary_plot(
    shap_attack_values,
    X_sample,
    plot_type="bar",
    max_display=15,
    show=False
)
plt.title("SHAP Summary Bar Plot (Top 15 Features - Attack Class)", fontsize=13, pad=12)
plt.tight_layout()
plt.savefig(bar_plot_path, dpi=300, bbox_inches="tight")
plt.close()

print(f"Generating SHAP summary dot/beeswarm plot -> {dot_plot_path}...")
plt.figure(figsize=(10, 8))
shap.summary_plot(
    shap_attack_values,
    X_sample,
    max_display=15,
    show=False
)
plt.title("SHAP Summary Beeswarm/Dot Plot (Top 15 Features - Attack Class)", fontsize=13, pad=12)
plt.tight_layout()
plt.savefig(dot_plot_path, dpi=300, bbox_inches="tight")
plt.close()

# 8. Single example row explanation
correct_attack_indices = [
    i for i, (actual, pred) in enumerate(zip(y_sample.values, preds_sample))
    if actual == 1 and pred == 1
]

if correct_attack_indices:
    example_idx = correct_attack_indices[0]
    example_row = sample_df.iloc[example_idx]
    
    if len(shap_explanation.shape) == 3:
        example_shap_vals = shap_explanation.values[example_idx, :, 1]
    else:
        example_shap_vals = shap_explanation.values[example_idx, :]

    # Top 5 features that contributed most towards attack classification
    sorted_indices = np.argsort(-example_shap_vals)[:5]

    print("\n" + "="*75)
    print("EXAMPLE ROW EXPLANATION (Correctly Flagged 'attack')")
    print("="*75)
    print(f"Source file : {example_row['source_file']}")
    print(f"True label  : {example_row['label']}")
    print(f"Prediction  : attack (binary=1)")
    print("\nTop 5 contributing features towards attack classification:")
    for rank, idx in enumerate(sorted_indices, 1):
        feat_name = feature_cols[idx]
        shap_val = example_shap_vals[idx]
        feat_val = example_row[feat_name]
        print(f"  {rank}. Feature '{feat_name}' (value: {feat_val:.4f}) contributed {shap_val:+.4f} towards the attack classification")
    print("="*75 + "\n")

print(f"SHAP explanation completed successfully.")
print(f"Plots saved:\n  - {bar_plot_path}\n  - {dot_plot_path}")
