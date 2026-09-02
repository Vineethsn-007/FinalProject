import pandas as pd
import joblib

DATA_FILE = r"C:\Users\cse\final project\processed\combined_sample.csv"
MODEL_FILE = r"C:\Users\cse\final project\processed\anomaly_model.pkl"

df = pd.read_csv(DATA_FILE)
model = joblib.load(MODEL_FILE)

feature_cols = [c for c in df.columns if c not in ["label", "source_file"]]

attack_df = df[df["label"] == "attack"].copy()
attack_df["prediction"] = model.predict(attack_df[feature_cols])
attack_df["detected"] = attack_df["prediction"] == -1

# Breakdown by source file (attack subtype)
breakdown = attack_df.groupby("source_file")["detected"].agg(["mean", "count"])
breakdown["mean"] = (breakdown["mean"] * 100).round(2)
breakdown = breakdown.sort_values("mean")
print(breakdown)