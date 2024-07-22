"""
Data Splitter Module

This module provides functionality to split the dataset into training and testing sets.

Usage:
    To test this module, navigate to the project root directory and run:
    python3 src/data_splitter.py
"""
from sklearn.model_selection import train_test_split

def split_data(X, y, test_size, random_state):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state)
    
    return X_train, X_test, y_train, y_test

if __name__ == "__main__":
    from config import default_config
    from data_loader import load_data
    from preprocessor import preprocess_data
    from feature_engineer import engineer_features

    df = load_data(default_config['data_path'], default_config['data_table_name'])
    df = preprocess_data(df)
    df = engineer_features(df)

    X = df.drop(default_config['target_column'], axis=1)
    y = df[default_config['target_column']]

    X_train, X_test, y_train, y_test = split_data(
        X, y, default_config['test_size'], default_config['random_state'])

    print(f"Training set shape: {X_train.shape}")
    print(f"Test set shape: {X_test.shape}")