# IoT Threat Detection and Autonomous Defense Pipeline

A machine learning and agentic system for detecting, classifying, and mitigating IoT botnet attacks (Mirai and BASHLITE/Gafgyt) using the N-BaIoT dataset.

---

## 🌟 Key Features

1. **Anomaly Detection (Unsupervised)**:
   - Isolation Forest models trained on benign traffic to identify anomalous network behavior without prior knowledge of attack signatures.
2. **Supervised Threat Classification**:
   - Random Forest classifiers (full 115 features and 15 reduced features) evaluated under strict cross-device holdout (devices 1–7 for training, devices 8–9 held out for testing).
3. **Model Explainability (XAI)**:
   - Global and local feature attribution using SHAP (`TreeExplainer`), producing summary beeswarm and bar plots.
4. **Autonomous Agent Pipeline (LangGraph)**:
   - StateGraph multi-node workflow:
     - `behavior_profiler_node` (per-device statistical baseline tracking)
     - `anomaly_detection_node` (Isolation Forest anomaly scoring)
     - `threat_attribution_node` (Random Forest attack attribution + MITRE ATT&CK mapping)
     - `mitigation_planner_node` (Automated response strategy planning)
     - `risk_governor_node` (Risk score aggregation and human-readable explanation generation)

---

## 📂 Project Structure

```
.
├── agent_pipeline.py              # LangGraph autonomous threat analysis pipeline
├── build_dataset.py               # Memory-efficient chunked dataset builder
├── evaluate_attack_breakdown.py   # Detection breakdown per attack subtype
├── explain_model.py               # SHAP feature importance & visual explanations
├── explore_dataset.py             # Dataset inspection and summary statistics
├── subscriber.py                  # Real-time message/stream subscriber component
├── train_model.py                 # Initial unscaled Isolation Forest training
├── train_model_scaled.py          # Scaled Isolation Forest experiment
├── train_model_supervised.py      # Random Forest baseline with random train/test split
├── train_model_supervised_v2.py   # Random Forest with device-holdout validation
├── train_reduced_models.py        # RF and Isolation Forest trained on top 15 features
├── requirements.txt               # Python package dependencies
├── processed/
│   ├── anomaly_model.pkl          # Trained Isolation Forest model
│   ├── anomaly_model_reduced.pkl  # 15-feature Isolation Forest model
│   ├── rf_model_v2.pkl            # Full-feature Random Forest model
│   ├── rf_model_reduced.pkl       # 15-feature Random Forest model
│   ├── reduced_feature_list.json  # Ordered list of 15 key features
│   ├── shap_summary_bar.png       # Global feature importance bar chart
│   └── shap_summary_dot.png       # Feature impact beeswarm plot
└── README.md
```

---

## 🚀 Getting Started

### 1. Installation

```bash
git clone https://github.com/Vineethsn-007/FinalProject.git
cd FinalProject
pip install -r requirements.txt
```

### 2. Running the Agentic Pipeline

```bash
python agent_pipeline.py
```

### 3. Model Explainability & SHAP Visualizations

```bash
python explain_model.py
```

### 4. Training Reduced Models (15 Features)

```bash
python train_reduced_models.py
```

---

## 🛡️ MITRE ATT&CK Mapping & Mitigation

| Attack Subtype | MITRE ATT&CK Technique | Automated Mitigation Action |
| :--- | :--- | :--- |
| **Mirai** | `T1498` (Network Denial of Service) | Isolate device from network |
| **Gafgyt (BASHLITE)** | `T1498.001` (Direct Network Flood) | Apply traffic rate limiting |
| **Unknown Anomaly** | `T1046` (Network Service Discovery) | Flag for manual security review |

---

## 📊 Dataset Reference

Based on the [N-BaIoT dataset](http://archive.ics.uci.edu/ml/datasets/detection_of_IoT_botnet_attacks_N_BaIoT) from UCI Machine Learning Repository.
