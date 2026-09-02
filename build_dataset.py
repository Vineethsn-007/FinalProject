import pandas as pd
import glob
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "nbaiot", "nbaiot")
if not os.path.exists(DATA_DIR) or len(glob.glob(os.path.join(DATA_DIR, "*.csv"))) == 0:
    DATA_DIR = os.path.join(BASE_DIR, "nbaiot")

OUTPUT_DIR = os.path.join(BASE_DIR, "processed")
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "combined_sample.csv")

SAMPLES_PER_FILE = 10000   # adjust based on how much RAM you have

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Exclude metadata files from processing
EXCLUDE_FILES = {"data_summary.csv", "device_info.csv", "features.csv"}
files = [f for f in glob.glob(os.path.join(DATA_DIR, "*.csv")) if os.path.basename(f).lower() not in EXCLUDE_FILES]
print(f"Found {len(files)} traffic files to process")

first_write = True

for i, f in enumerate(files):
    fname = os.path.basename(f).lower()
    label = "benign" if "benign" in fname else "attack"

    print(f"[{i+1}/{len(files)}] Processing {fname} ...")

    # Read only a sample using chunked reading (memory efficient)
    reader = pd.read_csv(f, chunksize=SAMPLES_PER_FILE)
    chunk = next(reader)   # take just the first chunk as our sample

    chunk["label"] = label
    chunk["source_file"] = fname

    chunk.to_csv(OUTPUT_FILE, mode="a", header=first_write, index=False)
    first_write = False

print(f"\nDone. Combined sample saved to {OUTPUT_FILE}")

# Quick summary
final_df = pd.read_csv(OUTPUT_FILE)
print(final_df["label"].value_counts())
print("Total rows:", len(final_df))