"""
Model Trainer Module

This module provides functionality to train different machine learning models. 

Usage:
    To test this module, navigate to the project root directory and run:
    python3 src/model_trainer.py
"""
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

def train_model(X, y, model_name, model_params):
    if model_name == 'svm':
        model = SVC(**model_params)
    elif model_name == 'logistic_regression':
        model = LogisticRegression(**model_params)
    elif model_name == 'random_forest':
        model = RandomForestClassifier(**model_params)
    else:
        raise ValueError(f"Unknown model: {model_name}")
    
    model.fit(X, y)

    return model

if __name__ == "__main__":
    from config import default_config
    from data_loader import load_data
    from preprocessor import preprocess_data
    from feature_engineer import engineer_features
    from data_splitter import split_data

    df = load_data(default_config['data_path'], default_config['data_table_name'])
    df = preprocess_data(df)
    df = engineer_features(df)

    X = df.drop(default_config['target_column'], axis=1)
    y = df[default_config['target_column']]

    X_train, X_test, y_train, y_test = split_data(
        X, y, default_config['test_size'], default_config['random_state'])

    for model_name, model_params in default_config['models'].items():
        model = train_model(X_train, y_train, model_name, model_params)
        print(f"Trained {model_name}")