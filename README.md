# AI-Powered Network Intrusion Detection System (NIDS) 🛡️

![Status](https://img.shields.io/badge/Status-Active-brightgreen)
![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![Frameworks](https://img.shields.io/badge/Frameworks-TensorFlow%20%7C%20Flask%20%7C%20Streamlit-orange)

An end-to-end Machine Learning, Deep Learning, and Explainable AI (XAI) pipeline designed to detect cybersecurity threats within network traffic using the **CICIDS-2017 Dataset**.

---

## 📌 Project Overview
Traditional Network Intrusion Detection Systems (like Snort or Suricata) rely on rigid, signature-based rules that fail to detect novel zero-day attacks. This project implements an **Ensemble AI System** that merges the robust tabular data processing of **XGBoost** with the sequential/temporal modeling strengths of a **Bidirectional LSTM (BiLSTM)**. 

To solve the "black box" problem of AI in cybersecurity, the project also integrates **SHAP (SHapley Additive exPlanations)** to provide transparent, human-readable insights into *why* the AI flagged a specific network flow as malicious.

### Key Features
- **End-to-End Pipeline:** Automated data merging, cleaning, normalization, and class rebalancing using **SMOTE**.
- **Deep Learning & Gradient Boosting:** Uses XGBoost, LightGBM, Random Forest, and BiLSTM architectures.
- **Explainable AI (XAI):** Generates SHAP Waterfall, Beeswarm, and Bar charts to dissect model decisions.
- **Microservices Deployment:**
  - **Flask REST API:** A backend routing service that loads the saved models and runs real-time inference on new network packets.
  - **Streamlit Dashboard:** A sleek, interactive frontend interface for Security Operations Center (SOC) analysts to upload traffic logs, view alerts, and interpret AI decisions.

---

## 🏗️ System Architecture

1. **Ingest Module:** Reads raw PCAP/CSV network flow logs.
2. **Preprocessing Engine (Step 1):** Cleans anomalies, scales features (`StandardScaler`), and encodes Labels. Applies SMOTE to up-sample rare attacks (like Botnets or Heartbleed).
3. **Training Grid (Steps 3-5):** Trains Base models, Deep Learning sequences (BiLSTM), and dynamically fuses them via Soft Voting Ensemble.
4. **XAI Explainer (Step 6):** Embeds the XGBoost model into `shap.TreeExplainer` to calculate local and global feature importance.
5. **Deployment:** The pipeline exports `.pkl` and `.h5` model artifacts to the `./models` folder. The Flask API accesses these to serve the Streamlit UI.

---

## 🚀 Quick Start Guide

### 1. Install Dependencies
Ensure you have Python 3.8+ installed, then run:
```bash
pip install -r requirements.txt
```

### 2. Prepare the Dataset
1. Download the **CICIDS-2017 Dataset** from [Kaggle](https://www.kaggle.com/datasets/cicdataset/cicids2017) or the [University of New Brunswick](https://www.unb.ca/cic/datasets/ids-2017.html).
2. Create a folder named `cicids2017_data` in the project root.
3. Extract all `.csv` files into the `cicids2017_data` directory.

### 3. Run the Training Pipeline
Run the fully automated offline training process:
```bash
python train_pipeline.py
```
> **Note:** This process involves heavy CPU/GPU matrix computations for SMOTE and the BiLSTM. Depending on your hardware, it may take a few minutes to hours. Once complete, it will save the final weights and scalers in `/models/`.

### 4. Launch the Applications (Backend & Frontend)
If you are on Windows, you can launch both services simultaneously by running:
```cmd
.\start_services.bat
```

**Manual Launch (Linux/Mac/Windows):**
Open two separate terminal windows:
- **Terminal 1 (Backend API):** `python app.py` (Runs on `localhost:5000`)
- **Terminal 2 (Frontend UI):** `streamlit run dashboard.py` (Runs on `localhost:8501`)

---

## 📊 File Organization
- `step1_preprocessing.py`: Data wrangling, cleaning, SMOTE, and scaling.
- `step2_eda.py`: Initial Exploratory Data Analysis & summary statistics.
- `step3_baseline_models.py`: Scikit-learn and XGBoost model definitions.
- `step4_bilstm_model.py`: TensorFlow/Keras neural network architecture.
- `step5_ensemble.py`: Soft voting ensemble logic combining XGB + BiLSTM.
- `step6_explainability.py`: Patched SHAP explanation wrapper for 3D Multiclass interpretation.
- `step7_save_models.py`: Exports serializable artifacts for web production.
- `app.py`: Flask application for real-time endpoint scoring.
- `dashboard.py`: Streamlit-powered GUI dashboard for operators.

---
*Created for our B.Tech Final Year Master Project*
