import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib

DATA_FILE = r"C:\Users\cse\final project\processed\combined_sample.csv"
MODEL_OUT = r"C:\Users\cse\final project\processed\rf_model.pkl"

df = pd.read_csv(DATA_FILE)
print("Loaded shape:", df.shape)

feature_cols = [c for c in df.columns if c not in ["label", "source_file"]]

df["binary_label"] = (df["label"] == "attack").astype(int)
X = df[feature_cols]
y = df["binary_label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)

y_pred = rf.predict(X_test)
print(classification_report(y_test, y_pred, target_names=["benign", "attack"]))

joblib.dump(rf, MODEL_OUT)
print(f"\nModel saved to {MODEL_OUT}")