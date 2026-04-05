# Master Project Report Outline: AI-Powered Network Intrusion Detection System
**Target Length:** ~60 Pages  
**Target Format:** IEEE / Standard University Format

---

## Declaration & Certificates (Pages i-iv)
- Title Page
- Declaration by the Student
- Certificate from the Supervisor
- Acknowledgements
- Abstract
- Table of Contents
- List of Figures
- List of Tables
- List of Abbreviations

---

## Chapter 1: Introduction & Motivation (Pages 1-5)
**1.1 Overview of Network Security**
- Evolution of cyber threats and network intrusions.
- Traditional rule-based NIDS (e.g., Snort, Suricata) vs. AI-driven systems.

**1.2 Problem Statement**
- The challenge of zero-day attacks and high false positive rates in current NIDS.
- The "black box" problem of AI/ML in cybersecurity (lack of trust/explainability).

**1.3 Objectives of the Project**
- To develop an accurate ML/DL hybrid intrusion detection system.
- To address severe class imbalance using SMOTE.
- To implement Explainable AI (SHAP) for transparent alerts.
- To build a real-time web dashboard for visualization.

**1.4 Scope and Limitations**
- Focus on the CICIDS-2017 dataset.

**1.5 Organization of the Report**

---

## Chapter 2: Literature Review (Pages 6-13)
**2.1 Evolution of Intrusion Detection Systems**
**2.2 Machine Learning in NIDS**
- Review of 3-4 papers using Random Forest, SVM, and XGBoost on network datasets.
**2.3 Deep Learning for Network Traffic Classification**
- Review of 3-4 papers using RNNs, LSTM, and BiLSTM architectures for temporal traffic analysis.
**2.4 Explainable AI (XAI) in Cybersecurity**
- Review of 2-3 papers deploying SHAP and LIME to interpret deep learning security models.
**2.5 Summary and Research Gap**
- Why an ensemble of XGBoost + BiLSTM combined with SHAP fills the current gaps in the literature.

---

## Chapter 3: Dataset Description & Preprocessing (Pages 14-23)
**3.1 The CICIDS-2017 Dataset**
- Origin, capture environment, and significance.
- Attack categories present (DoS, DDoS, Brute Force, Web Attacks, Botnet).

**3.2 Exploratory Data Analysis (EDA)**
- Class distribution and the severe imbalance problem.
- Feature correlation analysis and mutual information.

**3.3 Data Cleaning & Preparation**
- Handling infinite values, nulls, and duplicate rows.
- Data scaling techniques (StandardScaler) and Label Encoding.

**3.4 Synthetic Minority Over-sampling Technique (SMOTE)**
- Mathematical intuition behind SMOTE.
- Application and effect on the training distribution.
- Reshaping data for time-series compatibility (windowing for BiLSTM).

---

## Chapter 4: Methodology & Model Architecture (Pages 24-34)
**4.1 Overall System Architecture**
- Flowchart of the end-to-end pipeline (Data ingestion -> Preprocessing -> Prediction -> Explanation).

**4.2 Baseline Machine Learning Models**
- Random Forest: Theory and hyperparameter selection.
- XGBoost: Theory, tree boosting, and objective function optimization.
- LightGBM: Handling large data with leaf-wise tree growth.

**4.3 Deep Learning Model: Bidirectional LSTM (BiLSTM)**
- Architecture diagram (Input -> BiLSTM layers -> Dense layers -> Softmax).
- Importance of bidirectional sequence processing for network flows.
- Activation functions, dropout mechanisms, and backpropagation.

**4.4 Hybrid Ensemble Strategy (Soft Voting)**
- Combining the robustness of gradient boosting (XGBoost) with the temporal pattern recognition of BiLSTM.
- Mathematical formulation of soft voting aggregation.

---

## Chapter 5: Results & Evaluation (Pages 35-43)
**5.1 Evaluation Metrics Formulation**
- Accuracy, Precision (Macro/Micro), Recall, F1-Score, and ROC-AUC.

**5.2 Baseline Model Results**
- Comparison table for Random Forest, LightGBM, and XGBoost.
- Analysis of Confusion Matrices for minority vs. majority classes.

**5.3 Deep Learning & Ensemble Performance**
- Training/Validation Loss and Accuracy curves for the BiLSTM.
- Final Ensemble evaluation.
- Expected Results Achieved: XGBoost (~98%), BiLSTM (~97%), Ensemble (~98.5%+).

**5.4 Computational Efficiency**
- Training time comparison.
- Inference latency per sample (critical for real-time NIDS deployment).

---

## Chapter 6: Explainability Analysis (Pages 44-50)
**6.1 The Need for XAI in Security**
**6.2 SHAP (SHapley Additive exPlanations)**
- Game theory background and Shapley values calculation.

**6.3 Global Interpretability**
- Analysis of the SHAP Summary Plot (Top 20 absolute impact features).
- Which network flow features uniquely define DoS vs. PortScan attacks.

**6.4 Local Interpretability (Sample Triage)**
- Step-by-step breakdown of a single threat using SHAP Waterfall plots.
- Translating SHAP values into actionable plain-English SOC analyst alerts.

---

## Chapter 7: Dashboard & Deployment (Pages 51-56)
**7.1 Application Architecture**
- Technologies used: Flask (Backend API), Streamlit (Frontend Dashboard).

**7.2 REST API Development (Flask)**
- Endpoint design (`/predict`, `/health`).
- Loading artifacts (Models, Scalers) into memory efficiently.

**7.3 User Interface (Streamlit Dashboard)**
- Page 1: Live Monitor (CSV ingest, visual alert tables, auto-refresh concepts).
- Page 2: Model Performance (Historical evaluation metrics).
- Page 3: Explainability Module (Interactive drill-down into flags).

---

## Chapter 8: Conclusion & Future Work (Pages 57-58)
**8.1 Project Summary**
- Recapping the successful synthesis of ML, DL, and XAI for NIDS.
**8.2 Limitations**
- Dataset dataset decay (CICIDS-2017 is getting older).
- High computational requirement for tree explainers on massive datasets.
**8.3 Future Work**
- Extending to live packet capture (pcap) rather than CSV batch analysis.
- Deployment using Docker/Kubernetes for cloud scaling.

---

## References (Pages 59-60)
*(IEEE Format Reference List)*
1. Sharafaldin, I., Lashkari, A.H., and Ghorbani, A.A., "Toward generating a new intrusion detection dataset and intrusion traffic characterization", 2018.
2. Lundberg, S.M. and Lee, S.I., "A Unified Approach to Interpreting Model Predictions", NeurIPS, 2017.
3. Chawla, N.V., et al. "SMOTE: synthetic minority over-sampling technique." Journal of artificial intelligence research, 2002.
*(Plus 7 additional references matching the literature review)*

---
## Appendix
- A. Installation Instructions and `requirements.txt`
- B. Code Snippets (Core training loops)
