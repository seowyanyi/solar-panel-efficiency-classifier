"""
Pre Processor Module

This module provides functionality to preprocess our data.
Cleans the data by handling missing values, removing duplicates, and standardizing formats

Usage:
    To test this module, navigate to the project root directory and run:
    python3 src/preprocessor.py
"""
import pandas as pd
from helper import print_heading

pd.options.mode.chained_assignment = None

def preprocess_data(df):
    # Clean all the strings first for easier analysis
    df = _clean_string_columns(df, ['Daily Solar Panel Efficiency', 'Daily Rainfall Total (mm)'])
    df = _convert_to_date(df, 'date')
    df = _remove_duplicates(df, 'date')
    df['month'] = df['date'].dt.month

    # Rainfall data cleaning
    df = _convert_to_float_column(df, 'Daily Rainfall Total (mm)', 'daily_rainfall_total_mm')
    df = conditional_rainfall_imputation(df, ['daily_rainfall_total_mm'])
    df = _drop_nulls_from_columns(df, ['daily_rainfall_total_mm'])
    df['mostly_no_rain'] = df['daily_rainfall_total_mm'] < 5

    # Sunshine Duration (hrs) and Cloud Cover (%) are missing in the exact same rows
    # The missing values are very little (13) so not a cause for concern
    df = _remove_missing_sunshine_cloud(df)

    # Only retain the features needed
    df_final = df[['Daily Solar Panel Efficiency', 'month', 'Sunshine Duration (hrs)', 'Cloud Cover (%)', 'mostly_no_rain']].copy()

    return df_final

def conditional_rainfall_imputation(df, rainfall_columns):
    """
    Perform conditional imputation for rainfall data when rainfall occurs within a 120-minute window.
    This function modifies the DataFrame in place, operating only on rows with null values.
    """
    null_mask = df[rainfall_columns].isnull().any(axis=1)

    # Case 0: If daily_rainfall_total_mm == 0, then all others are 0
    mask_daily_zero = (df['daily_rainfall_total_mm'] == 0) & null_mask
    for col in ['highest_120m_rainfall_mm', 'highest_60m_rainfall_mm', 'highest_30m_rainfall_mm']:
        df.loc[mask_daily_zero, col] = 0
    
    # Case 1: When highest_30m == highest_60m, then all the subsequent rainfall columns are the same
    mask_30m_60m_equal = (df['highest_30m_rainfall_mm'] == df['highest_60m_rainfall_mm']) & \
                         (df['highest_30m_rainfall_mm'].notnull()) & null_mask
    for col in ['highest_120m_rainfall_mm', 'daily_rainfall_total_mm']:
        df.loc[mask_30m_60m_equal, col] = df.loc[mask_30m_60m_equal, 'highest_30m_rainfall_mm']
    
    # Case 2: When highest_60m == highest_120m, then all the subsequent rainfall columns are the same
    mask_60m_120m_equal = (df['highest_60m_rainfall_mm'] == df['highest_120m_rainfall_mm']) & \
                          (df['highest_60m_rainfall_mm'].notnull()) & null_mask
    for col in ['daily_rainfall_total_mm']:
        df.loc[mask_60m_120m_equal, col] = df.loc[mask_60m_120m_equal, 'highest_60m_rainfall_mm']

    # Case 3: When highest_30m == highest_120m and highest_60m missing, then set highest_60m = highest_30m
    mask_30m_120m_equal = (df['highest_30m_rainfall_mm'] == df['highest_120m_rainfall_mm']) & \
                          (df['highest_30m_rainfall_mm'].notnull()) & \
                          (df['highest_60m_rainfall_mm'].isnull()) & null_mask
    df.loc[mask_30m_120m_equal, 'highest_60m_rainfall_mm'] = df.loc[mask_30m_120m_equal, 'highest_30m_rainfall_mm']
    
    # Case 4: When daily_rainfall_total_mm == highest_60m and highest_120m missing, then set highest_120m = highest_60m
    mask_daily_60m_equal = (df['daily_rainfall_total_mm'] == df['highest_60m_rainfall_mm']) & \
                           (df['daily_rainfall_total_mm'].notnull()) & \
                           (df['highest_120m_rainfall_mm'].isnull()) & null_mask
    df.loc[mask_daily_60m_equal, 'highest_120m_rainfall_mm'] = df.loc[mask_daily_60m_equal, 'highest_60m_rainfall_mm']

    return df

def _convert_to_date(df, column_name):
    """
    Convert a column in the DataFrame from string date format 'DD/MM/YYYY' to date.
    
    :param df: pandas DataFrame
    :param column_name: string, name of the column to convert
    :return: The modified DataFrame
    """
    try:
        # Convert the column to datetime first
        df[column_name] = pd.to_datetime(df[column_name], format='%d/%m/%Y')
                
        print(f"Successfully converted '{column_name}' to date.")
        print(f"New dtype: {df[column_name].dtype}")
        
        # Show some examples of the converted dates
        print("\nFirst few converted dates:")
        print(df[column_name].head())
        
        # Show min and max dates
        print(f"\nDate range: from {df[column_name].min()} to {df[column_name].max()}")
        
    except ValueError as e:
        print(f"Error converting '{column_name}' to date: {e}")
        print("Please ensure all dates are in the format 'DD/MM/YYYY'")
    
    return df

def _check_valid_floats(df, column):
    def is_valid_float(value):
        if pd.isna(value):
            return False
        try:
            float(value)
            return True
        except ValueError:
            return False

    return df[column].apply(is_valid_float)

def _convert_to_float_column(df, check_column, new_column):
    """
    Creates a new column with float values, setting invalid floats to NaN. 
    
    :param df: pandas DataFrame
    :param check_column: string, name of the column to check for valid floats
    :param new_column: string, name of the new column to create
    :return: The modified DataFrame
    """
    valid_floats = _check_valid_floats(df, check_column)
    
    # Create new column, converting valid floats and setting invalid to NaN
    df[new_column] = df[check_column].where(valid_floats).astype(float)    

    total_values = len(df)
    valid_count = valid_floats.sum()
    invalid_count = total_values - valid_count
    
    # Return the modified DataFrame
    return df

def _clean_string_columns(df, columns):
    for col in columns:
        df[col] = df[col].str.lower().str.strip().str.replace(' ', '_', regex=False)
    return df

def _remove_missing_sunshine_cloud(df):
    """
    Remove rows with missing 'Sunshine Duration (hrs)' or 'Cloud Cover (%)' data in place.
    
    :param df: pandas DataFrame
    """    
    # Identify rows to remove
    rows_to_remove = df['Sunshine Duration (hrs)'].isna() | df['Cloud Cover (%)'].isna()
    
    # Remove the rows in place
    df.drop(df[rows_to_remove].index, inplace=True)
    
    # Reset the index
    df.reset_index(drop=True, inplace=True)
    
    return df

def _drop_nulls_from_columns(df, columns):
    return df.dropna(subset=columns)

def _remove_duplicates(df, column):
    return df.drop_duplicates(subset=column, keep='first')    

if __name__ == "__main__":
    from config import default_config
    from data_loader import load_data
    df = load_data(default_config['data_path'], default_config['data_table_name'])

    features_used = ['Daily Solar Panel Efficiency', 'date', 'Sunshine Duration (hrs)', 'Cloud Cover (%)', 'Daily Rainfall Total (mm)']

    print_heading("PREPROCESSING", 1)
    print(df[features_used].info())
    print(df[features_used].head(10))
    print(df[features_used].describe())

    print_heading("AFTER", 2)
    df_preprocessed = preprocess_data(df)
    print(df_preprocessed.info())
    print(df_preprocessed.head(10))
    print(df_preprocessed.describe())