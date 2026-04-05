import os
import step1_preprocessing
import step2_eda
import step3_baseline_models
import step4_bilstm_model
import step5_ensemble
import step6_explainability
import step7_save_models

import warnings
warnings.filterwarnings('ignore')

def main():
    print("="*80)
    print(" AI-POWERED NETWORK INTRUSION DETECTION SYSTEM (NIDS) PIPELINE ")
    print("="*80)
    
    # Define directories
    DATA_DIR = "./cicids2017_data/"
    MODELS_DIR = "./models/"
    PLOTS_DIR = "./plots/"
    
    # Ensure directories exist
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)
    
    print("\n[STEP 1 & 2] PREPROCESSING AND EDA")
    print("-" * 40)
    print(f"Please ensure CSV files are present in {DATA_DIR}")
    
    try:
        # Step 1: Preprocessing
        data_dict = step1_preprocessing.preprocess_pipeline(DATA_DIR)
        X_train, X_test = data_dict['X_train'], data_dict['X_test']
        y_train, y_test = data_dict['y_train'], data_dict['y_test']
        scaler = data_dict['scaler']
        label_encoder = data_dict['label_encoder']
        feature_names = data_dict['feature_names']
        
        # Step 2: EDA on raw data
        df_raw = step1_preprocessing.load_and_merge_data(DATA_DIR)
        df_clean = step1_preprocessing.clean_data(df_raw)
        step2_eda.run_eda(df_clean)
        del df_raw, df_clean # Free memory
        
    except FileNotFoundError as e:
        print(f"ERROR: {e}")
        print(f"Please download CICIDS-2017 dataset and extract CSVs to {DATA_DIR}.")
        print("Pipeline execution paused until data is available.")
        return

    print("\n[STEP 3] BASELINE MODELS")
    print("-" * 40)
    models_dict = step3_baseline_models.run_baseline_models(
        X_train, y_train, X_test, y_test, label_encoder, save_model_dir=MODELS_DIR
    )
    xgb_model = models_dict['XGBoost']
    
    print("\n[STEP 4] DEEP LEARNING (BiLSTM)")
    print("-" * 40)
    bilstm_model, _ = step4_bilstm_model.train_and_evaluate_bilstm(
        X_train, y_train, X_test, y_test, label_encoder, window_size=10, save_model_dir=MODELS_DIR
    )
    
    print("\n[STEP 5] ENSEMBLE MODEL")
    print("-" * 40)
    step5_ensemble.build_and_evaluate_ensemble(
        xgb_model, bilstm_model, X_test, y_test, window_size=10
    )
    
    print("\n[STEP 6] EXPLAINABILITY (SHAP)")
    print("-" * 40)
    class_names = [str(cls) for cls in label_encoder.classes_]
    # Take a small sample of test set for SHAP to save time
    X_sample = X_test[:100] 
    step6_explainability.run_shap_analysis(
        xgb_model, X_sample, class_names, feature_names, save_dir=PLOTS_DIR
    )
    
    print("\n[STEP 7] SAVING FINAL ARTIFACTS")
    print("-" * 40)
    step7_save_models.save_all_artifacts(
        xgb_model, bilstm_model, scaler, label_encoder, save_dir=MODELS_DIR
    )
    
    print("\n" + "="*80)
    print(" PIPELINE COMPLETED SUCCESSFULLY!")
    print(" You can now run the web API using: python app.py")
    print(" And start the dashboard using: streamlit run dashboard.py")
    print("="*80)


if __name__ == "__main__":
    main()
