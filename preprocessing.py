"""
Customer Segmentation - Data Preprocessing Module
================================================
Handles data cleaning, missing value imputation, duplicate removal,
and feature normalization for customer segmentation analysis.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')


def load_data(filepath: str) -> pd.DataFrame:
    """
    Load customer data from CSV file.

    Args:
        filepath: Path to the customer_data.csv file

    Returns:
        DataFrame containing raw customer data
    """
    df = pd.read_csv(filepath)
    return df


def handle_missing_values(df: pd.DataFrame) -> tuple:
    """
    Handle missing values in the dataset.
    - Age: Fill with median age
    - AnnualIncome: Fill with median income

    Args:
        df: Raw DataFrame with potential missing values

    Returns:
        Tuple of (cleaned DataFrame, count of missing values fixed)
    """
    df_clean = df.copy()

    # Count missing values BEFORE filling
    missing_before = df_clean.isnull().sum().sum()

    # Fill Age missing values with median
    if df_clean['Age'].isnull().sum() > 0:
        median_age = df_clean['Age'].median()
        df_clean['Age'] = df_clean['Age'].fillna(median_age)

    # Fill AnnualIncome missing values with median
    if df_clean['AnnualIncome'].isnull().sum() > 0:
        median_income = df_clean['AnnualIncome'].median()
        df_clean['AnnualIncome'] = df_clean['AnnualIncome'].fillna(median_income)

    missing_after = df_clean.isnull().sum().sum()
    missing_fixed = missing_before - missing_after

    return df_clean, missing_fixed


def remove_duplicates(df: pd.DataFrame) -> tuple:
    """
    Remove duplicate customer records based on CustomerID.

    Args:
        df: DataFrame potentially containing duplicates

    Returns:
        Tuple of (DataFrame with duplicates removed, count removed)
    """
    initial_count = len(df)
    df_clean = df.drop_duplicates(subset=['CustomerID'], keep='first')
    removed = initial_count - len(df_clean)
    return df_clean, removed


def normalize_features(df: pd.DataFrame, features: list) -> tuple:
    """
    Normalize numerical features using StandardScaler (Z-score normalization).

    Args:
        df: DataFrame containing numerical features
        features: List of column names to normalize

    Returns:
        Tuple of (normalized DataFrame, fitted StandardScaler instance)
    """
    scaler = StandardScaler()
    df_scaled = df.copy()

    # Fit and transform the specified features
    df_scaled[features] = scaler.fit_transform(df[features])

    return df_scaled, scaler


def preprocess_data(filepath: str) -> tuple:
    """
    Complete preprocessing pipeline.

    Args:
        filepath: Path to customer_data.csv

    Returns:
        Tuple of (preprocessed DataFrame, scaled DataFrame, preprocessing summary dict)
    """
    # Load data
    df = load_data(filepath)
    original_shape = df.shape

    # Handle missing values (track count before filling)
    df, missing_handled = handle_missing_values(df)

    # Remove duplicates
    df, duplicates_removed = remove_duplicates(df)

    # Ensure correct data types
    df['Age'] = df['Age'].astype(int)
    df['AnnualIncome'] = df['AnnualIncome'].astype(int)
    df['SpendingScore'] = df['SpendingScore'].astype(int)
    df['TotalSpent'] = df['TotalSpent'].astype(int)
    df['PurchaseCount'] = df['PurchaseCount'].astype(int)

    # Features for clustering
    cluster_features = ['Age', 'AnnualIncome', 'SpendingScore', 'TotalSpent', 'PurchaseCount']

    # Normalize features
    df_scaled, scaler = normalize_features(df, cluster_features)

    # Preprocessing summary
    summary = {
        'original_rows': original_shape[0],
        'original_columns': original_shape[1],
        'final_rows': len(df),
        'final_columns': len(df.columns),
        'missing_values_handled': missing_handled,
        'duplicates_removed': duplicates_removed,
        'features_normalized': cluster_features,
        'scaler': scaler
    }

    return df, df_scaled, summary


def get_preprocessing_report(summary: dict) -> str:
    """
    Generate a formatted preprocessing summary report.

    Args:
        summary: Dictionary containing preprocessing statistics

    Returns:
        Formatted string report
    """
    report = f"""
    ╔══════════════════════════════════════════════════════════════╗
    ║              DATA PREPROCESSING SUMMARY REPORT               ║
    ╠══════════════════════════════════════════════════════════════╣
    ║  Original Dataset:     {summary['original_rows']:>6} rows x {summary['original_columns']:>2} columns         ║
    ║  Final Dataset:        {summary['final_rows']:>6} rows x {summary['final_columns']:>2} columns         ║
    ║  Missing Values Fixed: {summary['missing_values_handled']:>6}                              ║
    ║  Duplicates Removed:   {summary['duplicates_removed']:>6}                              ║
    ║  Features Normalized:  {', '.join(summary['features_normalized']):<30}    ║
    ╚══════════════════════════════════════════════════════════════╝
    """
    return report


if __name__ == "__main__":
    # Test preprocessing pipeline
    df, df_scaled, summary = preprocess_data("customer_data.csv")
    print(get_preprocessing_report(summary))
    print("\nPreprocessed Data Sample:")
    print(df.head())
