import pandas as pd
import glob
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "nbaiot", "nbaiot")
if not os.path.exists(DATA_DIR) or len(glob.glob(os.path.join(DATA_DIR, "*.csv"))) == 0:
    DATA_DIR = os.path.join(BASE_DIR, "nbaiot")

files = glob.glob(os.path.join(DATA_DIR, "*.csv"))
print(f"Dataset directory: {DATA_DIR}")
print(f"Found {len(files)} CSV files\n")

for f in files[:5]:
    size_mb = os.path.getsize(f) / (1024 * 1024)
    print(f"{os.path.basename(f)} - {size_mb:.1f} MB")

# Peek at one benign and one attack file without loading fully
benign_file = [f for f in files if "benign" in f.lower()][0]
attack_file = [f for f in files if "mirai" in f.lower()][0]

df_benign_head = pd.read_csv(benign_file, nrows=5)
df_attack_head = pd.read_csv(attack_file, nrows=5)

print("\n--- Benign sample ---")
print(df_benign_head)
print("\nColumns:", list(df_benign_head.columns))
print("Number of columns:", len(df_benign_head.columns))

print("\n--- Attack sample ---")
print(df_attack_head)