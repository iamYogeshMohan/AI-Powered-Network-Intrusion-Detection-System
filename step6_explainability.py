import os
import shap
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import warnings

warnings.filterwarnings('ignore')

def run_shap_analysis(xgb_model, X_sample, class_names, feature_names, save_dir='./plots'):
    """
    Computes SHAP values for the XGBoost model and generates global and local explainability plots.
    
    Args:
        xgb_model: Trained XGBoost model.
        X_sample (np.ndarray): A small sample of test data to run SHAP on (explaining large datasets takes forever).
        class_names (list): List of class names.
        feature_names (list): List of feature names.
        save_dir (str): Directory to save plots.
    """
    print("\n--- Running SHAP Explainability Analysis ---")
    os.makedirs(save_dir, exist_ok=True)
    
    # 1. Initialize TreeExplainer
    # TreeExplainer is heavily optimized for XGBoost
    print("Computing SHAP values (this may take a few minutes depending on sample size)...")
    explainer = shap.TreeExplainer(xgb_model)
    shap_values = explainer.shap_values(X_sample)
    
    # For multi-class XGBoost, shap_values is typically a list of arrays (one for each class)
    # The shape of each array is (num_samples, num_features)
    is_multiclass = isinstance(shap_values, list) or (isinstance(shap_values, np.ndarray) and len(shap_values.shape) == 3)
    
    # 2. SHAP Summary Bar Chart (Top 20 Features, Global Importance)
    print("Generating SHAP summary bar chart...")
    plt.figure()
    shap.summary_plot(
        shap_values, X_sample, feature_names=feature_names, 
        class_names=class_names, max_display=20, plot_type="bar", show=False
    )
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'shap_summary_bar.png'))
    plt.close()
    
    # 3. SHAP Beeswarm Plot
    print("Generating SHAP beeswarm plot...")
    plt.figure()
    if is_multiclass:
        # For beeswarm, we usually plot it for a specific class. 
        # We will plot it for class 1 (which could be the first attack class) if it exists
        target_class_idx = 1 if len(class_names) > 1 else 0
        print(f"Plotting beeswarm for class: {class_names[target_class_idx]}")
        sv_target = shap_values[target_class_idx] if isinstance(shap_values, list) else shap_values[:, :, target_class_idx]
        shap.summary_plot(sv_target, X_sample, feature_names=feature_names, show=False)
    else:
        shap.summary_plot(shap_values, X_sample, feature_names=feature_names, show=False)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'shap_beeswarm.png'))
    plt.close()
    
    # 4. SHAP Waterfall Chart (Local Explainability for 1 sample)
    print("Generating SHAP waterfall chart for 1 sample prediction...")
    # Waterfall plot requires the newer Explanation object
    expected_value = explainer.expected_value
    sample_idx = 0  # Pick the first instance
    
    # We create an Explanation object for the specific target class
    # Suppose we want to explain why this sample was predicted as its predicted class
    pred_probs = xgb_model.predict_proba(X_sample[sample_idx:sample_idx+1])
    predicted_class_idx = np.argmax(pred_probs[0])
    
    if is_multiclass:
        ev = expected_value[predicted_class_idx]
        sv = shap_values[predicted_class_idx][sample_idx]
    else:
        if isinstance(shap_values, np.ndarray) and len(shap_values.shape) == 3:
            # SHAP 0.4+ returns a 3D array for multiclass
            ev = expected_value[predicted_class_idx] if isinstance(expected_value, (list, np.ndarray)) else expected_value
            sv = shap_values[sample_idx, :, predicted_class_idx]
        else:
            ev = expected_value
            sv = shap_values[sample_idx]
        
    explanation = shap.Explanation(
        values=sv,
        base_values=ev,
        data=X_sample[sample_idx],
        feature_names=feature_names
    )
    
    plt.figure()
    shap.plots.waterfall(explanation, max_display=10, show=False)
    plt.title(f"Waterfall plot for sample {sample_idx} (Predicted: {class_names[predicted_class_idx]})")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'shap_waterfall.png'))
    plt.close()
    
    # 5. Print top 10 most important features for each attack class
    print("\n--- Top 10 Most Important Features per Class ---")
    if is_multiclass:
        for i, class_name in enumerate(class_names):
            sv_class = shap_values[i] if isinstance(shap_values, list) else shap_values[:, :, i]
            vals = np.abs(sv_class).mean(0)
            feature_importance = pd.DataFrame(list(zip(feature_names, vals)), columns=['Feature', 'Importance'])
            feature_importance.sort_values(by=['Importance'], ascending=False, inplace=True)
            print(f"\nClass: {class_name}")
            print(feature_importance.head(10).to_string(index=False))
    else:
        vals = np.abs(shap_values).mean(0)
        feature_importance = pd.DataFrame(list(zip(feature_names, vals)), columns=['Feature', 'Importance'])
        feature_importance.sort_values(by=['Importance'], ascending=False, inplace=True)
        print("\nOverall Top Features:")
        print(feature_importance.head(10).to_string(index=False))

if __name__ == "__main__":
    pass
