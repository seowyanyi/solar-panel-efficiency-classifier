"""
Experiment Manager Module

This module orchestrates the entire machine learning pipeline, including data loading,
preprocessing, feature engineering, model training, and evaluation. It also handles
saving and printing of experiment results.

Usage:
    To run this module with a custom description:
    python3 src/experiment_manager.py --description "Your custom description"

    To run this module with default timestamp description:
    python3 src/experiment_manager.py
"""
import json
import os
import argparse
from datetime import datetime
from data_loader import load_data
from preprocessor import preprocess_data
from feature_engineer import engineer_features
from data_splitter import split_data
from model_trainer import train_model
from model_evaluator import evaluate_model
from helper import print_heading

class ExperimentManager:
    def __init__(self, config):
        self.config = config
        self.results = {}
        self.description = None

    def get_description(self):
        parser = argparse.ArgumentParser(description="Run machine learning experiments")
        parser.add_argument("--description", type=str, help="Description for the experiment")
        args = parser.parse_args()
        
        self.description = args.description if args.description else datetime.now().strftime("%d_%b_%Y_%H_%M_%S")
        return self.description

    def run_experiments(self):
        df = load_data(self.config['data_path'], self.config['data_table_name'])
        print_heading("PREPROCESSING", 1)
        df = preprocess_data(df)
        print(df.info())
        print(df.head(10))
        print(df.describe())

        print_heading("FEATURE ENGINEERING", 1)
        df = engineer_features(df)
        print(df.info())
        print(df.head(10))
        print(df.describe())

        X = df.drop(self.config['target_column'], axis=1)
        y = df[self.config['target_column']]

        X_train, X_test, y_train, y_test = split_data(
            X, y, self.config['test_size'], self.config['random_state'])

        for model_name, model_params in self.config['models'].items():
            print_heading(f"Training and evaluating {model_name}", 2)
            model = train_model(X_train, y_train, model_name, model_params)
            test_results = evaluate_model(model, X_test, y_test)
            
            self.results[model_name] = {
                'test': test_results,
                'parameters': model_params
            }

    def save_results(self):
        timestamp = datetime.now().strftime("%d_%b_%Y_%H_%M_%S")
        filename = f"results_{timestamp}.json"
        
        experiments_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'experiments')
        os.makedirs(experiments_dir, exist_ok=True)
        
        filepath = os.path.join(experiments_dir, filename)
        
        results_with_description = {
            "description": self.description,
            "results": self.results
        }
        
        with open(filepath, 'w') as f:
            json.dump(results_with_description, f, indent=4)
        
        print(f"Results saved to {filepath}")

    def print_results(self):
        print(f"Experiment Description: {self.description}")

        for model_name, results in self.results.items():
            print(f"\nResults for {model_name}:")
            print(json.dumps(results, sort_keys=True, indent=4))

def parse_args():
    parser = argparse.ArgumentParser(description="Run machine learning experiments")
    parser.add_argument("--description", type=str, help="Description for the experiment")
    return parser.parse_args()

if __name__ == "__main__":
    from config import default_config
    
    experiment_manager = ExperimentManager(default_config)
    experiment_manager.get_description()
    experiment_manager.run_experiments()
    experiment_manager.print_results()
    experiment_manager.save_results()