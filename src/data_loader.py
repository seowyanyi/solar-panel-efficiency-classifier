"""
Data Loader Module

This module provides functionality to load data from a SQLite database
into a pandas DataFrame.

Usage:
    To test this module, navigate to the project root directory and run:
    python3 src/data_loader.py
"""
import os
import sqlite3
import pandas as pd

def load_data(db_path, table_name):
    absolute_path = os.path.dirname(__file__)
    full_path = os.path.join(absolute_path, db_path)
    conn = sqlite3.connect(full_path)
    query = f"SELECT * FROM {table_name}"
    df = pd.read_sql_query(query, conn)
    conn.close()
    return df

if __name__ == "__main__":
    from config import default_config
    df = load_data(default_config['data_path'], default_config['data_table_name'])
    print(df.head())
    print(df.info())