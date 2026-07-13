import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from utils import logger, TARGET_COL, RANDOM_STATE, DATA_RAW_DIR, DATA_PROCESSED_DIR

def load_data(filepath):
    """Load dataset from CSV file."""
    logger.info(f"Loading raw data from {filepath}")
    df = pd.read_csv(filepath)
    logger.info(f"Dataset loaded with shape: {df.shape}")
    return df

def get_diagnostics(df):
    """Log dataset diagnostics."""
    diagnostics = {}
    diagnostics["shape"] = df.shape
    diagnostics["duplicates"] = int(df.duplicated().sum())
    diagnostics["missing_values"] = df.isnull().sum().to_dict()
    
    logger.info(f"Shape of dataset: {df.shape}")
    logger.info(f"Number of duplicate rows: {diagnostics['duplicates']}")
    
    # Missing values summary
    missing_with_count = {k: v for k, v in diagnostics["missing_values"].items() if v > 0}
    logger.info(f"Columns with missing values: {missing_with_count}")
    
    return diagnostics

def clean_data(df):
    """Clean the data: remove duplicates, fix impossible values."""
    logger.info("Starting data cleaning...")
    
    # 1. Remove duplicate rows
    duplicates_count = df.duplicated().sum()
    if duplicates_count > 0:
        df = df.drop_duplicates().reset_index(drop=True)
        logger.info(f"Removed {duplicates_count} duplicate rows. New shape: {df.shape}")
    else:
        logger.info("No duplicate rows found.")
        
    # 2. Handle impossible values (domain knowledge)
    # Area (sq ft) cannot be negative or zero. Let's make it NaN so imputation can handle it later, or drop.
    if "Area (sq ft)" in df.columns:
        invalid_area = (df["Area (sq ft)"] <= 0).sum()
        if invalid_area > 0:
            logger.info(f"Found {invalid_area} houses with invalid Area (<= 0). Setting them to NaN.")
            df.loc[df["Area (sq ft)"] <= 0, "Area (sq ft)"] = np.nan
            
    # Age of House cannot be negative
    if "Age of House" in df.columns:
        invalid_age = (df["Age of House"] < 0).sum()
        if invalid_age > 0:
            logger.info(f"Found {invalid_age} houses with invalid Age (< 0). Setting them to NaN.")
            df.loc[df["Age of House"] < 0, "Age of House"] = np.nan
            
    # Price cannot be negative or zero
    if TARGET_COL in df.columns:
        invalid_price = (df[TARGET_COL] <= 0).sum()
        if invalid_price > 0:
            logger.info(f"Found {invalid_price} houses with invalid Price (<= 0). Removing them.")
            df = df[df[TARGET_COL] > 0].reset_index(drop=True)
            
    return df

def detect_outliers_zscore(df, column, threshold=3.0):
    """Detect outliers using Z-score."""
    mean = df[column].mean()
    std = df[column].std()
    z_scores = (df[column] - mean) / std
    outliers = df[np.abs(z_scores) > threshold]
    return outliers.index.tolist()

def detect_outliers_iqr(df, column):
    """Detect outliers using Interquartile Range (IQR)."""
    q1 = df[column].quantile(0.25)
    q3 = df[column].quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    outliers = df[(df[column] < lower_bound) | (df[column] > upper_bound)]
    return outliers.index.tolist(), lower_bound, upper_bound

def handle_outliers(df, column, method="cap"):
    """Handle outliers by capping or dropping."""
    outliers_idx, lower_bound, upper_bound = detect_outliers_iqr(df, column)
    logger.info(f"Detected {len(outliers_idx)} outliers in '{column}' using IQR. Bounds: [{lower_bound:.2f}, {upper_bound:.2f}]")
    
    if len(outliers_idx) == 0:
        return df
        
    if method == "cap":
        logger.info(f"Capping outliers in '{column}' to bounds.")
        df[column] = np.clip(df[column], lower_bound, upper_bound)
    elif method == "drop":
        logger.info(f"Dropping {len(outliers_idx)} outlier rows from '{column}'.")
        df = df.drop(index=outliers_idx).reset_index(drop=True)
        
    return df

def split_and_save_data(df, target_col=TARGET_COL, test_size=0.2):
    """Split data into train/test sets and save to processed directory."""
    logger.info(f"Splitting data into train ({(1-test_size)*100:.0f}%) and test ({test_size*100:.0f}%) sets.")
    
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE
    )
    
    # Save split sets
    if not os.path.exists(DATA_PROCESSED_DIR):
        os.makedirs(DATA_PROCESSED_DIR)
        
    X_train.to_csv(os.path.join(DATA_PROCESSED_DIR, "X_train.csv"), index=False)
    X_test.to_csv(os.path.join(DATA_PROCESSED_DIR, "X_test.csv"), index=False)
    y_train.to_csv(os.path.join(DATA_PROCESSED_DIR, "y_train.csv"), index=False)
    y_test.to_csv(os.path.join(DATA_PROCESSED_DIR, "y_test.csv"), index=False)
    
    logger.info("Saved train and test sets to data/processed/")
    return X_train, X_test, y_train, y_test

def run_preprocessing_pipeline():
    """Run the end-to-end preprocessing pipeline."""
    raw_path = os.path.join(DATA_RAW_DIR, "house_prices.csv")
    if not os.path.exists(raw_path):
        raise FileNotFoundError(f"Raw data file not found at {raw_path}. Run generate_data.py first.")
        
    df = load_data(raw_path)
    get_diagnostics(df)
    
    # Clean data
    df_cleaned = clean_data(df)
    
    # Handle outliers on target column 'Price' and feature column 'Area (sq ft)'
    # We drop extreme price outliers (like our $50M synthetic outlier) and cap Area outliers
    # We do outlier capping after cleaning
    df_cleaned = handle_outliers(df_cleaned, TARGET_COL, method="drop")
    if "Area (sq ft)" in df_cleaned.columns:
        # Before capping Area, we should fill NaN or let pipeline handle it. 
        # Capping works on non-null values, so we clip them. clip handles NaNs properly.
        df_cleaned = handle_outliers(df_cleaned, "Area (sq ft)", method="cap")
        
    X_train, X_test, y_train, y_test = split_and_save_data(df_cleaned)
    logger.info("Data preprocessing completed successfully.")
    return X_train, X_test, y_train, y_test

if __name__ == "__main__":
    from utils import setup_logging
    setup_logging()
    run_preprocessing_pipeline()
