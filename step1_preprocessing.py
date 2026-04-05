import os
import glob
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from imblearn.over_sampling import SMOTE
import warnings

warnings.filterwarnings('ignore')

def load_and_merge_data(data_dir: str) -> pd.DataFrame:
    """
    Loads all CSV files from the specified directory and merges them into a single DataFrame.
    
    Args:
        data_dir (str): Path to the directory containing CICIDS-2017 CSV files.
        
    Returns:
        pd.DataFrame: Merged pandas DataFrame containing all data.
    """
    print(f"Loading CSV files from {data_dir}...")
    csv_files = glob.glob(os.path.join(data_dir, "*.csv"))
    
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in directory: {data_dir}")
        
    df_list = []
    for file in csv_files:
        print(f"Reading {os.path.basename(file)}...")
        # Note: CICIDS-2017 might have encoding issues or trailing spaces in column names
        df = pd.read_csv(file, encoding='cp1252', low_memory=False)
        df_list.append(df)
        
    merged_df = pd.concat(df_list, ignore_index=True)
    
    # Clean up column names (remove leading/trailing spaces)
    merged_df.columns = merged_df.columns.str.strip()
    print(f"Successfully merged {len(csv_files)} files. Total shape: {merged_df.shape}")
    
    return merged_df

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cleans the data by dropping duplicates, columns with >50% nulls, 
    and handling infinite/NaN values.
    
    Args:
        df (pd.DataFrame): The raw merged DataFrame.
        
    Returns:
        pd.DataFrame: Cleaned DataFrame.
    """
    print("Starting data cleaning...")
    initial_shape = df.shape
    
    # Drop duplicate rows
    df = df.drop_duplicates()
    print(f"Dropped duplicates. Shape changed from {initial_shape} to {df.shape}")
    
    # Drop columns with > 50% null values
    threshold = len(df) * 0.5
    df = df.dropna(thresh=threshold, axis=1)
    print(f"Dropped columns with >50% null values. Current shape: {df.shape}")
    
    # Replace infinite values with NaN
    df = df.replace([np.inf, -np.inf], np.nan)
    
    # Fill remaining NaN values with median for numerical columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
    
    # If there are any categorical columns with NaNs, drop those rows or fill with mode.
    # Usually the label column ('Label') has no NaNs.
    df = df.dropna()
    print(f"Filled NaNs and dropped remaining nulls. Final clean shape: {df.shape}")
    
    return df

def encode_and_scale(df: pd.DataFrame, label_col: str = 'Label'):
    """
    Encodes the categorical label column and normalizes the feature columns.
    
    Args:
        df (pd.DataFrame): Cleaned DataFrame.
        label_col (str): The name of the target/label column.
        
    Returns:
        tuple: (X_scaled, y_encoded, scaler, label_encoder, feature_names)
    """
    print("Encoding labels and scaling features...")
    
    # Separate features and target
    X = df.drop(columns=[label_col])
    y = df[label_col]
    feature_names = X.columns.tolist()
    
    # Encode labels
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    print(f"Label classes found: {le.classes_}")
    
    # Ensure X only contains numeric data (CICIDS-2017 mostly has numeric features)
    non_numeric_cols = X.select_dtypes(exclude=[np.number]).columns
    if len(non_numeric_cols) > 0:
        print(f"Warning: Found non-numeric columns in features, dropping them: {non_numeric_cols.tolist()}")
        X = X.drop(columns=non_numeric_cols)
        feature_names = X.columns.tolist()
    
    # Normalize features using StandardScaler
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    print("Scaling and encoding completed.")
    return X_scaled, y_encoded, scaler, le, feature_names

def apply_smote_and_split(X, y, test_size=0.2, random_state=42):
    """
    Splits the data into train/test sets and applies SMOTE to the training set 
    to handle class imbalance.
    
    Args:
        X (np.ndarray): Scaled feature matrix.
        y (np.ndarray): Encoded labels.
        test_size (float): Proportion of the dataset to include in the test split.
        random_state (int): Random seed.
        
    Returns:
        tuple: (X_train_resampled, X_test, y_train_resampled, y_test)
    """
    print("Splitting data into train/test sets (80/20)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    print(f"Original train set shape: {X_train.shape}, Test set shape: {X_test.shape}")
    print("Applying SMOTE to balance minority attack classes (this may take a while)...")
    
    # Notice: k_neighbors must be less than the minimum class size. We set a low default if small classes exist.
    # To handle extreme minority classes, a common practice is checking class distribution first.
    class_counts = np.bincount(y_train)
    min_class_count = np.min(class_counts)
    k_neighbors = min(5, min_class_count - 1) if min_class_count > 1 else 1
    
    if min_class_count <= 1:
        print("Warning: Some classes have <= 1 sample in training data. SMOTE might fail for them.")
        # Alternatively, we could filter out classes with <= 1 samples before splitting
        smote = SMOTE(random_state=random_state, k_neighbors=1)
    else:
        smote = SMOTE(random_state=random_state, k_neighbors=k_neighbors)
        
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
    
    print(f"Resampled train set shape: {X_train_res.shape}")
    return X_train_res, X_test, y_train_res, y_test

def preprocess_pipeline(data_dir: str):
    """
    Executes the full data preprocessing pipeline.
    
    Args:
        data_dir (str): The folder containing the CICIDS-2017 .csv files.
    """
    df_raw = load_and_merge_data(data_dir)
    df_clean = clean_data(df_raw)
    
    # Usually the label column is named 'Label' but sometimes there are spaces
    # It was stripped during load, so 'Label' should be correct.
    label_col = 'Label' if 'Label' in df_clean.columns else df_clean.columns[-1]
    
    X_scaled, y_encoded, scaler, label_encoder, feature_names = encode_and_scale(df_clean, label_col=label_col)
    
    X_train, X_test, y_train, y_test = apply_smote_and_split(X_scaled, y_encoded)
    
    print("Data Preprocessing Step 1 completed successfully!")
    
    # Typically we return or save the processed data here
    return {
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'scaler': scaler,
        'label_encoder': label_encoder,
        'feature_names': feature_names
    }

if __name__ == "__main__":
    # Specify the directory where your CICIDS-2017 CSV files are stored
    DATA_DIRECTORY = "./cicids2017_data/"
    
    # Create dummy directory if testing
    os.makedirs(DATA_DIRECTORY, exist_ok=True)
    
    # Note: To run this, place the actual CSV files in the 'cicids2017_data' folder.
    print(f"Please ensure CSV files are present in {DATA_DIRECTORY} before running.")
    
    # Uncomment to run when data is available
    # processed_data = preprocess_pipeline(DATA_DIRECTORY)
