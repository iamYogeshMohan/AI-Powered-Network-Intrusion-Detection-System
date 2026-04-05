import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_selection import mutual_info_classif
import os
import warnings

warnings.filterwarnings('ignore')

def plot_class_distribution(df: pd.DataFrame, label_col: str = 'Label', save_dir: str = './plots'):
    """
    Plots a bar chart showing the distribution of the attack classes.
    
    Args:
        df (pd.DataFrame): The DataFrame containing the label column.
        label_col (str): The name of the label column.
        save_dir (str): Directory to save the generated plot.
    """
    os.makedirs(save_dir, exist_ok=True)
    
    plt.figure(figsize=(12, 6))
    class_counts = df[label_col].value_counts()
    
    sns.barplot(x=class_counts.index, y=class_counts.values, palette='viridis')
    plt.title('Distribution of Network Traffic Classes (CICIDS-2017)')
    plt.xlabel('Attack Class')
    plt.ylabel('Count')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    
    save_path = os.path.join(save_dir, 'class_distribution.png')
    plt.savefig(save_path)
    plt.close()
    print(f"Saved class distribution plot to {save_path}")

def plot_correlation_heatmap(df: pd.DataFrame, top_n: int = 20, save_dir: str = './plots'):
    """
    Plots a correlation heatmap containing the top N most variable features.
    
    Args:
        df (pd.DataFrame): The input DataFrame.
        top_n (int): Number of numerical features to include based on variance.
        save_dir (str): Directory to save the plot.
    """
    print(f"Generating correlation heatmap for top {top_n} numeric features...")
    os.makedirs(save_dir, exist_ok=True)
    
    # Use only numeric features
    numeric_df = df.select_dtypes(include=[np.number])
    
    # Select features with the highest variance
    variances = numeric_df.var().sort_values(ascending=False)
    top_features = variances.head(top_n).index
    
    corr_matrix = numeric_df[top_features].corr()
    
    plt.figure(figsize=(16, 12))
    sns.heatmap(corr_matrix, annot=False, cmap='coolwarm', linewidths=0.5)
    plt.title(f'Correlation Heatmap of Top {top_n} Features')
    plt.tight_layout()
    
    save_path = os.path.join(save_dir, 'correlation_heatmap.png')
    plt.savefig(save_path)
    plt.close()
    print(f"Saved correlation heatmap to {save_path}")

def plot_feature_importance(X_sample: pd.DataFrame, y_sample: pd.Series, top_k: int = 20, save_dir: str = './plots'):
    """
    Plots feature importance using mutual information classification. 
    Uses a sample of the data to avoid taking too much memory/time.
    
    Args:
        X_sample (pd.DataFrame): Subset of features.
        y_sample (pd.Series): Subset of labels.
        top_k (int): Number of top features to plot.
        save_dir (str): Directory to save the plot.
    """
    print("Calculating mutual information for feature importance...")
    os.makedirs(save_dir, exist_ok=True)
    
    # Calculate mutual information
    mi_scores = mutual_info_classif(X_sample, y_sample, random_state=42)
    mi_scores = pd.Series(mi_scores, index=X_sample.columns)
    mi_scores = mi_scores.sort_values(ascending=False)
    
    plt.figure(figsize=(12, 8))
    sns.barplot(x=mi_scores.head(top_k).values, y=mi_scores.head(top_k).index, palette='magma')
    plt.title(f'Top {top_k} Feature Importances via Mutual Information')
    plt.xlabel('Mutual Information Score')
    plt.ylabel('Feature Name')
    plt.tight_layout()
    
    save_path = os.path.join(save_dir, 'feature_importance_mi.png')
    plt.savefig(save_path)
    plt.close()
    print(f"Saved feature importance plot to {save_path}")

def show_sample_rows_per_class(df: pd.DataFrame, label_col: str = 'Label'):
    """
    Prints one sample row for each unique attack class present in the dataset.
    
    Args:
        df (pd.DataFrame): The DataFrame containing data and labels.
        label_col (str): The column name containing the classes.
    """
    print("\n--- Sample Row for Each Attack Class ---")
    classes = df[label_col].unique()
    
    for cls in classes:
        print(f"\nClass: {cls}")
        sample = df[df[label_col] == cls].iloc[0]
        # Print top 5 features for brevity, along with the label
        print(sample.head().to_dict())

def run_eda(df: pd.DataFrame):
    """
    Runs the full Exploratory Data Analysis suite.
    
    Args:
        df (pd.DataFrame): Placed after initial clean, before encoding.
    """
    print("Starting Exploratory Data Analysis (EDA)...")
    label_col = 'Label' if 'Label' in df.columns else df.columns[-1]
    
    # 1. Plot class distribution
    plot_class_distribution(df, label_col)
    
    # 2. Plot correlation heatmap
    plot_correlation_heatmap(df, top_n=20)
    
    # 3. Plot feature importance (using small sample for speed)
    print("Sampling data for MI calculation (max 10000 rows)...")
    sample_df = df.sample(n=min(10000, len(df)), random_state=42)
    X_sample = sample_df.drop(columns=[label_col])
    # Drop categorical columns if any remain
    X_sample = X_sample.select_dtypes(include=[np.number])
    y_sample = sample_df[label_col]
    
    plot_feature_importance(X_sample, y_sample)
    
    # 4. Show sample rows
    show_sample_rows_per_class(df, label_col)
    
    print("EDA completed successfully.")

if __name__ == "__main__":
    # Dummy execution block
    # from step1_preprocessing import load_and_merge_data, clean_data
    # df_raw = load_and_merge_data("./cicids2017_data/")
    # df_clean = clean_data(df_raw)
    # run_eda(df_clean)
    pass
