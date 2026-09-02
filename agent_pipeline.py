import os
import joblib
import pandas as pd
import numpy as np
from typing import TypedDict, Optional, Dict, Any
from langgraph.graph import StateGraph, END

# Define file paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, "processed", "combined_sample.csv")
ANOMALY_MODEL_FILE = os.path.join(BASE_DIR, "processed", "anomaly_model.pkl")
RF_MODEL_FILE = os.path.join(BASE_DIR, "processed", "rf_model_v2.pkl")

# Global caches for performance
_baseline_cache: Dict[str, Any] = {}
_anomaly_model = None
_rf_model = None

# 1. Define shared ThreatState
class ThreatState(TypedDict, total=False):
    device_id: str
    features: dict
    is_anomaly: Optional[bool]
    anomaly_score: Optional[float]
    attack_type: Optional[str]
    mitre_technique: Optional[str]
    severity: Optional[str]
    mitigation_action: Optional[str]
    explanation: Optional[str]
    baseline_deviation: Optional[float]

# Helper to precompute and cache baseline stats for all devices
def load_all_baselines():
    global _baseline_cache
    if not _baseline_cache:
        df = pd.read_csv(DATA_FILE)
        device_id_col = df["source_file"].str.split(".").str[0]
        df = df.assign(device_id=device_id_col)
        feature_cols = [c for c in df.columns if c not in ["label", "source_file", "binary_label", "device_id"]]
        benign_df = df[df["label"] == "benign"]
        for dev, group in benign_df.groupby("device_id"):
            mean_s = group[feature_cols].mean()
            std_s = group[feature_cols].std().replace(0, 1e-6).fillna(1e-6)
            _baseline_cache[str(dev)] = (mean_s, std_s)

# MITRE ATT&CK technique mapping
MITRE_LOOKUP = {
    "mirai": "T1498 (Network Denial of Service)",
    "gafgyt": "T1498.001 (Direct Network Flood)",
    "unknown": "T1046 (Network Service Discovery)"
}

# Mitigation action mapping
MITIGATION_LOOKUP = {
    "mirai": "Isolate device from network",
    "gafgyt": "Apply traffic rate limiting",
    "unknown": "Flag for manual review"
}

# 2a. Behavior Profiler Node
def behavior_profiler_node(state: ThreatState) -> ThreatState:
    load_all_baselines()
    device_id = str(state.get("device_id", "1"))
    feat_dict = state.get("features", {})
    
    if device_id in _baseline_cache:
        mean_s, std_s = _baseline_cache[device_id]
        curr_s = pd.Series(feat_dict)[mean_s.index]
        z_scores = np.abs(curr_s - mean_s) / (std_s + 1e-6)
        avg_deviation = float(z_scores.mean())
    else:
        avg_deviation = 0.0

    new_state = dict(state)
    new_state["baseline_deviation"] = avg_deviation
    return new_state

# 2b. Anomaly Detection Node
def anomaly_detection_node(state: ThreatState) -> ThreatState:
    global _anomaly_model
    if _anomaly_model is None:
        _anomaly_model = joblib.load(ANOMALY_MODEL_FILE)
    
    feature_cols = getattr(_anomaly_model, "feature_names_in_", None)
    if feature_cols is not None:
        feat_df = pd.DataFrame([state["features"]])[feature_cols]
    else:
        feat_df = pd.DataFrame([state["features"]])
    
    pred = _anomaly_model.predict(feat_df)[0]
    score = float(_anomaly_model.decision_function(feat_df)[0])
    
    new_state = dict(state)
    new_state["is_anomaly"] = bool(pred == -1)
    new_state["anomaly_score"] = score
    return new_state

# 2c. Threat Attribution Node
def threat_attribution_node(state: ThreatState) -> ThreatState:
    global _rf_model
    if _rf_model is None:
        _rf_model = joblib.load(RF_MODEL_FILE)
    
    new_state = dict(state)
    
    # Only run meaningful logic if flagged as an anomaly
    if not state.get("is_anomaly", False):
        new_state["attack_type"] = None
        new_state["mitre_technique"] = None
        return new_state
    
    feature_cols = getattr(_rf_model, "feature_names_in_", None)
    if feature_cols is not None:
        feat_df = pd.DataFrame([state["features"]])[feature_cols]
    else:
        feat_df = pd.DataFrame([state["features"]])
    
    rf_pred = _rf_model.predict(feat_df)[0]
    
    if rf_pred == 1:
        feats = state["features"]
        # Rule-based logic based on jitter and weight magnitudes
        weight_val = feats.get("H_L0.1_weight", feats.get("MI_dir_L0.1_weight", 0.0))
        jitter_val = feats.get("HH_jit_L0.1_mean", feats.get("HH_jit_L0.01_mean", 0.0))
        
        if weight_val >= 3000 or jitter_val >= 1e8:
            attack_type = "mirai"
        elif weight_val >= 500 or jitter_val >= 1e5:
            attack_type = "gafgyt"
        else:
            attack_type = "unknown"
            
        mitre_tech = MITRE_LOOKUP.get(attack_type, MITRE_LOOKUP["unknown"])
    else:
        attack_type = "unknown"
        mitre_tech = MITRE_LOOKUP["unknown"]
    
    new_state["attack_type"] = attack_type
    new_state["mitre_technique"] = mitre_tech
    return new_state

# 2d. Mitigation Planner Node
def mitigation_planner_node(state: ThreatState) -> ThreatState:
    new_state = dict(state)
    
    if not state.get("is_anomaly", False):
        new_state["mitigation_action"] = "No action required - maintain standard monitoring"
        return new_state
    
    attack_type = state.get("attack_type", "unknown")
    mitigation_action = MITIGATION_LOOKUP.get(attack_type, MITIGATION_LOOKUP["unknown"])
    
    new_state["mitigation_action"] = mitigation_action
    return new_state

# 2e. Risk Governor Node
def risk_governor_node(state: ThreatState) -> ThreatState:
    new_state = dict(state)
    
    if not state.get("is_anomaly", False):
        new_state["severity"] = "low"
        new_state["explanation"] = "No anomaly detected, device operating within normal parameters."
        return new_state
    
    score = state.get("anomaly_score", 0.0)
    if score < -0.15:
        severity = "critical"
    elif score < -0.05:
        severity = "high"
    else:
        severity = "medium"
    
    device_id = state.get("device_id", "unknown")
    attack_type = state.get("attack_type", "unknown")
    mitre_technique = state.get("mitre_technique", "unknown")
    mitigation_action = state.get("mitigation_action", "Flag for manual review")
    
    explanation = (
        f"Device {device_id} flagged with an anomaly (anomaly score: {score:.4f}, baseline deviation: {new_state.get('baseline_deviation', 0.0):.2f} std devs, "
        f"severity: {severity}). Threat attributed to {attack_type} attack associated with MITRE ATT&CK {mitre_technique}. "
        f"Recommended mitigation action: {mitigation_action}."
    )
    
    new_state["severity"] = severity
    new_state["explanation"] = explanation
    return new_state

# 3. Wire into LangGraph StateGraph
def build_agent_pipeline():
    builder = StateGraph(ThreatState)
    
    # Add nodes
    builder.add_node("behavior_profiler", behavior_profiler_node)
    builder.add_node("anomaly_detection", anomaly_detection_node)
    builder.add_node("threat_attribution", threat_attribution_node)
    builder.add_node("mitigation_planner", mitigation_planner_node)
    builder.add_node("risk_governor", risk_governor_node)
    
    # Add sequential edges
    builder.set_entry_point("behavior_profiler")
    builder.add_edge("behavior_profiler", "anomaly_detection")
    builder.add_edge("anomaly_detection", "threat_attribution")
    builder.add_edge("threat_attribution", "mitigation_planner")
    builder.add_edge("mitigation_planner", "risk_governor")
    builder.add_edge("risk_governor", END)
    
    return builder.compile()

# 4. Test Block
if __name__ == "__main__":
    print(f"Loading dataset from {DATA_FILE}...")
    df = pd.read_csv(DATA_FILE)
    device_id_col = df["source_file"].str.split(".").str[0]
    df = df.assign(device_id=device_id_col)
    feature_cols = [c for c in df.columns if c not in ["label", "source_file", "binary_label", "device_id"]]

    print("Compiling LangGraph pipeline...")
    app = build_agent_pipeline()

    # Pick 3 representative sample rows: confirmed benign, confirmed mirai attack, confirmed gafgyt attack
    benign_row = df[df["label"] == "benign"].iloc[0]
    mirai_row = df[df["source_file"].str.contains("mirai", case=False, na=False)].iloc[10]
    gafgyt_row = df[df["source_file"].str.contains("gafgyt", case=False, na=False)].iloc[10]

    samples = [
        ("Sample 1: Confirmed Benign Row", benign_row),
        ("Sample 2: Confirmed Mirai Attack Row", mirai_row),
        ("Sample 3: Confirmed Gafgyt Attack Row", gafgyt_row)
    ]

    print("\n" + "="*80)
    print("RUNNING LANGGRAPH AGENT PIPELINE ON TEST SAMPLES")
    print("="*80 + "\n")

    for label, row in samples:
        initial_state: ThreatState = {
            "device_id": str(row["device_id"]),
            "features": row[feature_cols].to_dict(),
            "is_anomaly": None,
            "anomaly_score": None,
            "attack_type": None,
            "mitre_technique": None,
            "severity": None,
            "mitigation_action": None,
            "explanation": None,
            "baseline_deviation": None
        }

        final_state = app.invoke(initial_state)

        print(f"[{label}]")
        print(f"Source file : {row['source_file']}")
        print(f"True label  : {row['label']}")
        print(f"Severity    : {final_state.get('severity')}")
        print(f"Attack Type : {final_state.get('attack_type')}")
        print(f"Mitigation  : {final_state.get('mitigation_action')}")
        print(f"Explanation : {final_state.get('explanation')}\n" + "-"*80 + "\n")
