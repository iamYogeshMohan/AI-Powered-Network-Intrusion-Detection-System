import os
import joblib
import tensorflow as tf

def save_all_artifacts(xgb_model, bilstm_model, scaler, label_encoder, save_dir='./models'):
    """
    Saves all trained models and preprocessing transformers to disk.
    
    Args:
        xgb_model: Trained XGBoost classifier.
        bilstm_model (tf.keras.Model): Trained BiLSTM Keras model.
        scaler (StandardScaler): Fitted scikit-learn StandardScaler.
        label_encoder (LabelEncoder): Fitted scikit-learn LabelEncoder.
        save_dir (str): Directory to save the artifacts.
    """
    print(f"\n--- STEP 7: Saving Models and Artifacts to {save_dir} ---")
    os.makedirs(save_dir, exist_ok=True)
    
    # 1. Save XGBoost model
    xgb_path = os.path.join(save_dir, 'xgboost_nids.pkl')
    joblib.dump(xgb_model, xgb_path)
    print(f"Saved XGBoost model to: {xgb_path}")
    
    # 2. Save BiLSTM model
    bilstm_path = os.path.join(save_dir, 'bilstm_nids.h5')
    bilstm_model.save(bilstm_path)
    print(f"Saved BiLSTM model to: {bilstm_path}")
    
    # 3. Save StandardScaler
    scaler_path = os.path.join(save_dir, 'scaler.pkl')
    joblib.dump(scaler, scaler_path)
    print(f"Saved StandardScaler to: {scaler_path}")
    
    # 4. Save LabelEncoder
    le_path = os.path.join(save_dir, 'label_encoder.pkl')
    joblib.dump(label_encoder, le_path)
    print(f"Saved LabelEncoder to: {le_path}")
    
    print("All artifacts successfully saved!")

if __name__ == "__main__":
    pass
