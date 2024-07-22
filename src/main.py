"""
Main Module

This is the entry point for our machine learning pipeline. It coordinates
the execution of all pipeline stages through the Experiment Manager.

Usage:
    To run the entire pipeline, navigate to the project root directory and run:
    python3 src/main.py
"""
from config import default_config
from experiment_manager import ExperimentManager

def main():
    experiment_description = input("Enter a description for this experiment: ")
    experiment_manager = ExperimentManager(default_config, description=experiment_description)
    experiment_manager.run_experiments()
    experiment_manager.print_results()
    experiment_manager.save_results()

if __name__ == "__main__":
    main()