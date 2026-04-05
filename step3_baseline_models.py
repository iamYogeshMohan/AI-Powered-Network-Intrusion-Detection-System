import os
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, confusion_matrix, classification_report, 
                             roc_auc_score, roc_curve, auc)
from sklearn.preprocessing import label_binarize
import warnings

warnings.filterwarnings('ignore')

def evaluate_model(y_test, y_pred, y_prob, model_name, class_names, save_dir='./plots'):
    """
    Evaluates the model by calculating metrics, confusion matrix, and ROC-AUC.
    
    Args:
        y_test (array): True labels.
        y_pred (array): Predicted labels.
        y_prob (array): Predicted probabilities for each class.
        model_name (str): Name of the model.
        class_names (list): List of class names for interpretation.
        save_dir (str): Directory to save the evaluation plots.
    """
    os.makedirs(save_dir, exist_ok=True)
    print(f"\n--- Evaluation Metrics for {model_name} ---")
    
    # 1. Calculates Core Metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='macro')
    recall = recall_score(y_test, y_pred, average='macro')
    f1 = f1_score(y_test, y_pred, average='macro')
    
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f} (Macro)")
    print(f"Recall:    {recall:.4f} (Macro)")
    print(f"F1-Score:  {f1:.4f} (Macro)")
    
    # 2. Classification Report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=class_names))
    
    # 3. Confusion Matrix Heatmap
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title(f'Confusion Matrix - {model_name}')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'cm_{model_name}.png'))
    plt.close()
    
    # 4. ROC-AUC Curves (Per Class)
    num_classes = len(class_names)
    # Binarize labels for One-vs-Rest ROC computation
    y_test_bin = label_binarize(y_test, classes=range(num_classes))
    
    # Compute ROC curve and ROC area for each class
    fpr = dict()
    tpr = dict()
    roc_auc = dict()
    
    plt.figure(figsize=(10, 8))
    for i in range(num_classes):
        # We need to ensure that the class actually exists in y_test_bin
        if y_test_bin[:, i].sum() > 0:
            fpr[i], tpr[i], _ = roc_curve(y_test_bin[:, i], y_prob[:, i])
            roc_auc[i] = auc(fpr[i], tpr[i])
            plt.plot(fpr[i], tpr[i], lw=2, label=f'{class_names[i]} (area = {roc_auc[i]:.2f})')
            
    plt.plot([0, 1], [0, 1], 'k--', lw=2)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'Multi-class ROC - {model_name}')
    # Keep legend manageable, maybe just show top classes or place it outside
    plt.legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize='small')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'roc_{model_name}.png'))
    plt.close()
    
    print(f"Saved evaluation plots for {model_name} in {save_dir}")
    return accuracy, precision, recall, f1

def train_random_forest(X_train, y_train, X_test, y_test, class_names):
    """Trains a Random Forest classifier and evaluates it."""
    print("\n--- Training Random Forest ---")
    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    
    y_pred = rf.predict(X_test)
    y_prob = rf.predict_proba(X_test)
    
    evaluate_model(y_test, y_pred, y_prob, "Random_Forest", class_names)
    return rf

def train_xgboost(X_train, y_train, X_test, y_test, class_names, num_classes):
    """Trains an XGBoost classifier and evaluates it."""
    print("\n--- Training XGBoost ---")
    # objective multi:softprob for multiclass classification
    xgb = XGBClassifier(
        n_estimators=100, 
        learning_rate=0.1, 
        max_depth=6, 
        objective='multi:softprob', 
        num_class=num_classes,
        random_state=42,
        n_jobs=-1
    )
    xgb.fit(X_train, y_train)
    
    y_pred = xgb.predict(X_test)
    y_prob = xgb.predict_proba(X_test)
    
    evaluate_model(y_test, y_pred, y_prob, "XGBoost", class_names)
    return xgb

def train_lightgbm(X_train, y_train, X_test, y_test, class_names):
    """Trains a LightGBM classifier and evaluates it."""
    print("\n--- Training LightGBM ---")
    lgbm = LGBMClassifier(n_estimators=100, learning_rate=0.1, random_state=42, n_jobs=-1)
    lgbm.fit(X_train, y_train)
    
    y_pred = lgbm.predict(X_test)
    y_prob = lgbm.predict_proba(X_test)
    
    evaluate_model(y_test, y_pred, y_prob, "LightGBM", class_names)
    return lgbm

def run_baseline_models(X_train, y_train, X_test, y_test, label_encoder, save_model_dir='./models'):
    """
    Executes all baseline models and saves the best ones (like XGBoost) for later steps.
    """
    os.makedirs(save_model_dir, exist_ok=True)
    class_names = [str(cls) for cls in label_encoder.classes_]
    num_classes = len(class_names)
    
    # 1. Random Forest
    rf_model = train_random_forest(X_train, y_train, X_test, y_test, class_names)
    
    # 2. XGBoost
    xgb_model = train_xgboost(X_train, y_train, X_test, y_test, class_names, num_classes)
    
    # 3. LightGBM
    lgbm_model = train_lightgbm(X_train, y_train, X_test, y_test, class_names)
    
    # Save XGBoost model as requested in step 7 (can be done here or in separate script)
    xgb_save_path = os.path.join(save_model_dir, 'xgboost_nids.pkl')
    joblib.dump(xgb_model, xgb_save_path)
    print(f"\nSaved XGBoost model to {xgb_save_path}")
    
    return {
        'RandomForest': rf_model,
        'XGBoost': xgb_model,
        'LightGBM': lgbm_model
    }

if __name__ == "__main__":
    pass
