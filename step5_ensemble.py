import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import label_binarize
import warnings

warnings.filterwarnings('ignore')

def compute_metrics(y_true, y_prob):
    """
    Computes standard evaluation metrics.
    
    Args:
        y_true: True labels.
        y_prob: Predicted probabilities.
        
    Returns:
        dict: Custom metric mapping.
    """
    y_pred = np.argmax(y_prob, axis=1)
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average='macro')
    prec = precision_score(y_true, y_pred, average='macro')
    rec = recall_score(y_true, y_pred, average='macro')
    
    num_classes = y_prob.shape[1]
    y_true_bin = label_binarize(y_true, classes=range(num_classes))
    try:
        # Multi-class ROC AUC
        auc = roc_auc_score(y_true_bin, y_prob, average='macro', multi_class='ovr')
    except ValueError:
        auc = np.nan
        
    return {'Accuracy': acc, 'F1': f1, 'Precision': prec, 'Recall': rec, 'AUC': auc}

def build_and_evaluate_ensemble(xgb_model, bilstm_model, X_test, y_test, window_size=10):
    """
    Combines XGBoost and BiLSTM outputs via soft voting (averaging probabilities).
    
    Args:
        xgb_model: Trained XGBoost classifier.
        bilstm_model: Trained BiLSTM Keras model.
        X_test (np.ndarray): Original 2D test features for XGBoost.
        y_test (np.ndarray): Original 1D test labels.
        window_size (int): The window size used for BiLSTM sequences.
    """
    print("\n--- Building Ensemble Model (Soft Voting) ---")
    num_samples = len(X_test)
    
    # 1. Align the Test Set Sizes
    # Since BiLSTM uses sequences, it outputs (num_samples - window_size + 1) predictions.
    # We must slice the X_test for XGBoost to match the same instances.
    start_idx = window_size - 1
    
    X_test_aligned = X_test[start_idx:]
    y_test_aligned = y_test[start_idx:]
    
    print(f"Original test length: {num_samples}. Aligned test length: {len(X_test_aligned)}")
    
    # Generate sequences dynamically for BiLSTM to save memory if needed
    # But since it's testing, we can do it in-memory
    X_test_seq = []
    for i in range(len(X_test) - window_size + 1):
        X_test_seq.append(X_test[i:i + window_size])
    X_test_seq = np.array(X_test_seq)
    
    # 2. Get Probabilities
    print("Getting predictions from XGBoost...")
    xgb_probs = xgb_model.predict_proba(X_test_aligned)
    
    print("Getting predictions from BiLSTM...")
    bilstm_probs = bilstm_model.predict(X_test_seq)
    
    # 3. Soft Voting (Averaging)
    print("Calculating Ensemble probabilities...")
    ensemble_probs = (xgb_probs + bilstm_probs) / 2.0
    
    # 4. Evaluate all models on the aligned data to be perfectly fair
    print("\nCalculating metrics for comparison...")
    xgb_metrics = compute_metrics(y_test_aligned, xgb_probs)
    bilstm_metrics = compute_metrics(y_test_aligned, bilstm_probs)
    ensemble_metrics = compute_metrics(y_test_aligned, ensemble_probs)
    
    # 5. Print Comparison Table
    print("\n" + "="*80)
    print("FINAL MODEL COMPARISON TABLE")
    print("="*80)
    print(f"{'Model':<15} | {'Accuracy':<10} | {'F1':<10} | {'Precision':<10} | {'Recall':<10} | {'AUC':<10}")
    print("-" * 80)
    
    def print_row(name, m):
        print(f"{name:<15} | {m['Accuracy']:.4f}     | {m['F1']:.4f}     | {m['Precision']:.4f}     | {m['Recall']:.4f}     | {m['AUC']:.4f}")
        
    print_row("XGBoost", xgb_metrics)
    print_row("BiLSTM", bilstm_metrics)
    print_row("Ensemble", ensemble_metrics)
    print("="*80 + "\n")
    
    # Note: Ensembling typically performs best by taking advantage of 
    # structural patterns (trees) and temporal patterns (LSTM).
    
    return {
        'xgb': xgb_metrics,
        'bilstm': bilstm_metrics,
        'ensemble': ensemble_metrics
    }

if __name__ == "__main__":
    pass
