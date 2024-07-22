"""
Model Evaluator Module

This module provides functionality to evaluate trained models using various metrics

Usage:
    To test this module, navigate to the project root directory and run:
    python3 src/model_evaluator.py
"""
from sklearn.metrics import confusion_matrix
import json

def evaluate_model(model, X, y):
    y_pred = model.predict(X)
    cm = confusion_matrix(y, y_pred, labels=[0, 1, 2], normalize='true')

    important_true_positives = {}
    serious_misclassifications = {}
    others = {}

    class_mapping = {0: 'low', 1: 'medium', 2: 'high'}

    for i in range(3):
        for j in range(3):
            true_class = class_mapping[i]
            pred_class = class_mapping[j]
            rate = round(cm[i, j] * 100, 1)

            if true_class == pred_class and (true_class == 'high' or true_class == 'low'):
                important_true_positives[f'{true_class}_as_{pred_class}_Rate'] = rate
            elif (true_class == 'high' and pred_class == 'low') or (true_class == 'low' and pred_class == 'high'):
                serious_misclassifications[f'{true_class}_as_{pred_class}_Rate'] = rate
            else:
                others[f'{true_class}_as_{pred_class}_Rate'] = rate

    return {
        '1_important_true_positives': important_true_positives,
        '2_serious_misclassifications': serious_misclassifications,
        '3_others': others
    }

if __name__ == "__main__":
    from config import default_config
    from data_loader import load_data
    from preprocessor import preprocess_data
    from feature_engineer import engineer_features
    from data_splitter import split_data
    from model_trainer import train_model

    df = load_data(default_config['data_path'], default_config['data_table_name'])
    df = preprocess_data(df)
    df = engineer_features(df)

    X = df.drop(default_config['target_column'], axis=1)
    y = df[default_config['target_column']]

    X_train, X_test, y_train, y_test = split_data(
        X, y, default_config['test_size'], default_config['random_state'])

    for model_name, model_params in default_config['models'].items():
        model = train_model(X_train, y_train, model_name, model_params)
        results = evaluate_model(model, X_test, y_test)
        print(f"\nResults for {model_name}:")
        print(json.dumps(results, sort_keys=True, indent=4))