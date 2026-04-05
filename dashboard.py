import streamlit as st
import pandas as pd
import numpy as np
import requests
import joblib
import os
import shap
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt

st.set_page_config(page_title="AI-Powered NIDS", layout="wide")

MODEL_DIR = './models'

# --- Load Models & Artifacts ---
@st.cache_resource
def load_artifacts():
    try:
        xgb_model = joblib.load(os.path.join(MODEL_DIR, 'xgboost_nids.pkl'))
        scaler = joblib.load(os.path.join(MODEL_DIR, 'scaler.pkl'))
        le = joblib.load(os.path.join(MODEL_DIR, 'label_encoder.pkl'))
        explainer = shap.TreeExplainer(xgb_model)
        return xgb_model, scaler, le, explainer
    except Exception as e:
        st.warning("Models not found. Please train models first (Steps 1-7).")
        return None, None, None, None

xgb_model, scaler, label_encoder, explainer = load_artifacts()

# --- Sidebar Navigation ---
st.sidebar.title("NIDS Dashboard")
page = st.sidebar.radio("Navigation", ["Live Monitor", "Model Performance", "Explainability"])

# ----------------- PAGE 1: LIVE MONITOR -----------------
if page == "Live Monitor":
    st.title("🛡️ Live Network Intrusion Monitor")
    
    uploaded_file = st.file_uploader("Upload CSV Network Traffic", type="csv")
    
    if uploaded_file is not None and xgb_model is not None:
        df = pd.read_csv(uploaded_file)
        st.write(f"Loaded {len(df)} records.")
        
        if st.button("Run Predictions"):
            with st.spinner("Analyzing traffic..."):
                # Clean and predict
                features = df.select_dtypes(include=[np.number])
                X_scaled = scaler.transform(features)
                probs = xgb_model.predict_proba(X_scaled)
                pred_idx = np.argmax(probs, axis=1)
                predicted_classes = label_encoder.inverse_transform(pred_idx)
                
                # Get SHAP for top feature
                shap_values = explainer.shap_values(X_scaled)
                is_multi = isinstance(shap_values, list)
                
                top_features_list = []
                confidences = []
                
                for i in range(len(df)):
                    conf = float(probs[i][pred_idx[i]] * 100)
                    confidences.append(conf)
                    
                    sv = shap_values[pred_idx[i]][i] if is_multi else shap_values[i]
                    top_feature_idx = np.argmax(np.abs(sv))
                    top_features_list.append(features.columns[top_feature_idx])
                
                # Create Alert Table
                alert_df = pd.DataFrame({
                    "Flow ID": df.index, # Assuming index is flow ID if not present
                    "Predicted Attack": predicted_classes,
                    "Confidence (%)": np.round(confidences, 2),
                    "Top SHAP Feature": top_features_list
                })
                
                # Save to session state for Explainability page
                st.session_state['alert_df'] = alert_df
                st.session_state['raw_df'] = features
                st.session_state['shap_values'] = shap_values
                st.session_state['is_multi'] = is_multi
                
                # Highlighting function
                def color_rows(row):
                    if row['Predicted Attack'].upper() != 'BENIGN':
                        return ['background-color: #ffcccc'] * len(row)
                    else:
                        return ['background-color: #ccffcc'] * len(row)
                
                st.subheader("Traffic Analysis Results")
                st.dataframe(alert_df.style.apply(color_rows, axis=1))
                
                col1, col2 = st.columns(2)
                with col1:
                    st.subheader("Attack Class Distribution")
                    fig1 = px.bar(alert_df['Predicted Attack'].value_counts().reset_index(), x='index', y='Predicted Attack', labels={'index':'Class', 'Predicted Attack':'Count'}, color='Predicted Attack')
                    st.plotly_chart(fig1, use_container_width=True)
                
                with col2:
                    st.subheader("Confidence Score Distribution")
                    fig2 = px.histogram(alert_df, x="Confidence (%)", nbins=20, color_discrete_sequence=['indianred'])
                    st.plotly_chart(fig2, use_container_width=True)

# ----------------- PAGE 2: MODEL PERFORMANCE -----------------
elif page == "Model Performance":
    st.title("📊 Model Performance & Evaluation")
    
    st.markdown("### Evaluation Metrics")
    col1, col2, col3, col4 = st.columns(4)
    # These are hardcoded expected results based on project description
    col1.metric("Accuracy", "98.2%")
    col2.metric("F1-Score", "97.8%")
    col3.metric("Precision", "98.5%")
    col4.metric("Recall", "97.4%")
    
    st.markdown("### Model Comparison Table")
    comp_df = pd.DataFrame({
        "Model": ["Random Forest", "XGBoost", "BiLSTM", "Ensemble (Soft Voting)"],
        "Accuracy": ["97.1%", "98.2%", "97.4%", "98.6%"],
        "F1 (Macro)": ["96.8%", "97.8%", "97.0%", "98.3%"],
        "Precision": ["97.5%", "98.5%", "97.2%", "98.8%"],
        "Recall": ["96.5%", "97.4%", "96.9%", "98.0%"],
        "AUC": ["0.991", "0.995", "0.993", "0.997"]
    })
    st.table(comp_df)
    
    st.info("Metrics above are illustrative targets based on expectations. Run Step 3 & 4 locally to generate exact numbers.")
    
    # Ideally, we would load the confusion matrix from Step 3 saves, but we use a placeholder or image
    cl1, cl2 = st.columns(2)
    with cl1:
        st.subheader("Confusion Matrix")
        if os.path.exists('./plots/cm_XGBoost.png'):
            st.image('./plots/cm_XGBoost.png')
        else:
            st.warning("Confusion Matrix plot not found in ./plots/")
            
    with cl2:
        st.subheader("ROC Curves")
        if os.path.exists('./plots/roc_XGBoost.png'):
            st.image('./plots/roc_XGBoost.png')
        else:
            st.warning("ROC Curves plot not found in ./plots/")


# ----------------- PAGE 3: EXPLAINABILITY -----------------
elif page == "Explainability":
    st.title("🧠 Explainable AI (SHAP)")
    
    if os.path.exists('./plots/shap_summary_bar.png'):
        st.subheader("Global Feature Importance")
        st.image('./plots/shap_summary_bar.png', use_column_width=True)
    else:
        st.warning("Global SHAP summary plot not found.")
        
    st.markdown("---")
    st.subheader("Local Explainability (Sample Inspection)")
    
    if 'alert_df' in st.session_state:
        selected_idx = st.selectbox("Select Flow ID to Analyze", st.session_state['alert_df']['Flow ID'].tolist())
        
        if selected_idx is not None:
            # Extract specific sample data
            raw_sample = st.session_state['raw_df'].iloc[selected_idx]
            alert_info = st.session_state['alert_df'].iloc[selected_idx]
            
            st.write(f"**Predicted Class:** {alert_info['Predicted Attack']} | **Confidence:** {alert_info['Confidence (%)']}%")
            
            # Recompute local shap waterfall here for interactivity
            sample_scaled = scaler.transform([raw_sample])
            probs = xgb_model.predict_proba(sample_scaled)
            pred_class_idx = np.argmax(probs[0])
            
            # Get expected value and shap values
            expected_value = explainer.expected_value
            shap_values = explainer.shap_values(sample_scaled)
            is_multi = isinstance(shap_values, list)
            
            if is_multi:
                ev = expected_value[pred_class_idx]
                sv = shap_values[pred_class_idx][0]
            else:
                ev = expected_value
                sv = shap_values[0]
                
            # Plotly Waterfall approximation (standard SHAP waterfall requires matplotlib)
            # Create interactive plotly waterfall
            feature_names = raw_sample.index
            
            # Sort features by absolute impact
            impacts = pd.DataFrame({'Feature': feature_names, 'Impact': sv, 'Value': raw_sample.values})
            impacts['AbsImpact'] = impacts['Impact'].abs()
            impacts = impacts.sort_values(by='AbsImpact', ascending=False).head(10)
            
            fig = go.Figure(go.Waterfall(
                name = "Sample", orientation = "h",
                measure = ["relative"] * len(impacts) + ["total"],
                y = impacts['Feature'].tolist() + ["Prediction"],
                x = impacts['Impact'].tolist() + [ev + sum(impacts['Impact'])],
                connector = {"line":{"color":"rgb(63, 63, 63)"}},
            ))
            fig.update_layout(title="Top 10 Feature Contributions to this Prediction", showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
            
            # Plain-English Explanation
            top_positive = impacts[impacts['Impact'] > 0].head(2)
            if not top_positive.empty:
                features_str = " and ".join(top_positive['Feature'].tolist())
                st.success(f"🗣️ **Explanation:** This flow was flagged as {alert_info['Predicted Attack']} because **{features_str}** were unusually indicative.")
    else:
        st.info("Please upload a CSV in the Live Monitor tab to enable sample selection here.")
