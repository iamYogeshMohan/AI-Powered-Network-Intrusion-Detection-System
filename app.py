import os
import joblib
import numpy as np
import pandas as pd
import shap
from flask import Flask, request, jsonify

app = Flask(__name__)

# Load models and preprocessors globally
MODEL_DIR = './models'
xgb_model = None
scaler = None
label_encoder = None
explainer = None

def load_artifacts():
    """Loads the necessary ML artifacts into memory on startup."""
    global xgb_model, scaler, label_encoder, explainer
    print("Loading models and preprocessors...")
    try:
        xgb_model = joblib.load(os.path.join(MODEL_DIR, 'xgboost_nids.pkl'))
        scaler = joblib.load(os.path.join(MODEL_DIR, 'scaler.pkl'))
        label_encoder = joblib.load(os.path.join(MODEL_DIR, 'label_encoder.pkl'))
        # Initialize SHAP TreeExplainer
        # (This is very fast for trees compared to KernelExplainer)
        explainer = shap.TreeExplainer(xgb_model)
        print("Successfully loaded all artifacts.")
    except Exception as e:
        print(f"Error loading artifacts: {e}")

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    return jsonify({"status": "ok", "model": "NIDS v1.0"})

@app.route('/predict', methods=['POST'])
def predict():
    """
    Prediction endpoint.
    Expects JSON containing network traffic features.
    """
    if xgb_model is None:
        return jsonify({"error": "Model not loaded properly"}), 500
        
    try:
        data = request.json
        # Input can be a dictionary of features or a list of dictionaries
        if isinstance(data, dict):
            # Convert to DataFrame
            df = pd.DataFrame([data])
        elif isinstance(data, list):
            df = pd.DataFrame(data)
        else:
            return jsonify({"error": "Invalid input format"}), 400
            
        # Optional: ensure columns match expected trained columns
        # if 'Label' is in df, drop it
        if 'Label' in df.columns:
            df = df.drop(columns=['Label'])
            
        feature_names = df.columns.tolist()
        
        # 1. Scale Features
        # Warning: if df has non-numeric columns, it will fail here. User should pass clean data.
        X_scaled = scaler.transform(df)
        
        # 2. Predict Class and Probability (using XGBoost here as primary inference)
        probs = xgb_model.predict_proba(X_scaled)
        pred_idx = np.argmax(probs, axis=1)
        
        # Get string labels
        predicted_classes = label_encoder.inverse_transform(pred_idx)
        
        # 3. Compute SHAP Values to get top features triggering this specific alert
        shap_values = explainer.shap_values(X_scaled)
        
        is_multiclass = isinstance(shap_values, list) or (isinstance(shap_values, np.ndarray) and len(shap_values.shape) == 3)
        
        results = []
        for i in range(len(df)):
            conf = float(probs[i][pred_idx[i]] * 100)
            pred_class = predicted_classes[i]
            
            # Get top 3 features for this prediction
            if is_multiclass:
                if isinstance(shap_values, list):
                    sv = shap_values[pred_idx[i]][i]
                else:
                    sv = shap_values[i, :, pred_idx[i]]
            else:
                sv = shap_values[i]
                
            # Zip feature names with their absolute SHAP value impact
            feature_impact = list(zip(feature_names, np.abs(sv), sv))
            # Sort by absolute impact descending
            feature_impact.sort(key=lambda x: x[1], reverse=True)
            
            top_3_features = [
                {
                    "feature": feat[0], 
                    "impact_score": float(feat[1]),
                    "direction": "positive" if feat[2] > 0 else "negative"
                } 
                for feat in feature_impact[:3]
            ]
            
            results.append({
                "predicted_attack": pred_class,
                "confidence_percent": round(conf, 2),
                "top_shap_features": top_3_features
            })
            
        return jsonify(results if len(results) > 1 else results[0])
        
    except Exception as e:
        return jsonify({"error": str(e)}), 400

if __name__ == '__main__':
    load_artifacts()
    # Run the Flask app on default port 5000
    app.run(host='0.0.0.0', port=5000, debug=True)
