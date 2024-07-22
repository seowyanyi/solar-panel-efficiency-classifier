"""
Feature Engineer Module

This module provides functionality to create new features and transform existing ones
to improve model performance. It includes various feature engineering techniques
specific to our problem statement.

Usage:
    To test this module, navigate to the project root directory and run:
    python3 src/feature_engineer.py
"""
from helper import print_heading

def engineer_features(df):
    df = _encode_solar_efficiency(df)
    df = df.drop(columns=['Daily Solar Panel Efficiency'])
    return df

def _encode_solar_efficiency(df):
    """
    Encode the 'Daily Solar Panel Efficiency' column from categorical to integer values.
    """
    column='Daily Solar Panel Efficiency'

    # I use 0, 1, 2 also for easier indexing in confusion matrix later on
    efficiency_map = {
        'high': 2,
        'medium': 1,
        'low': 0
    }
    
    new_column = 'daily_solar_efficiency_encoded'
    
    df[new_column] = df[column].map(efficiency_map)    
    df[new_column] = df[new_column].astype(int)
    
    return df

if __name__ == "__main__":
    from config import default_config
    from data_loader import load_data
    from preprocessor import preprocess_data
    df = load_data(default_config['data_path'], default_config['data_table_name'])
    df_preprocessed = preprocess_data(df)

    print_heading("FEATURE ENGINEERING", 1)
    df_engineered = engineer_features(df_preprocessed)
    print(df_engineered.info())
    print(df_engineered.head())
    print(df_engineered.describe())