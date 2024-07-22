def print_heading(text, heading_type=3):
    width = 100  # Define a fixed width for the lines
    if heading_type == 1:
        print("#" * width)
        print("#" * width)
        print("#" * 40 + text.center(20) + "#" * 40)
        print("#" * width)
        print("#" * width)
    elif heading_type == 2:
        print("#" * width)
        print("#" * 40 + text.center(20) + "#" * 40)
        print("#" * width)
    elif heading_type == 3:
        print("#" * 40 + text.center(20) + "#" * 40)
    else:
        print("Invalid heading type. Please choose 1, 2, or 3.")

# For debugging
def print_category_info(df, column):
    """
    Print category information for a given column, sorted in ascending order.

    :param df: pandas DataFrame
    :param column: string, name of the column to analyze
    """
    value_counts = df[column].value_counts().sort_index()
    total_rows = df.shape[0]
    
    print(f"\n>>> {column}:")
    print(f"Number of unique categories: {len(value_counts)}")
    print(f"Total rows: {total_rows}")
    
    for value, count in value_counts.items():
        print(f"  {value}: {count}")

def get_rows_with_null_values(df, columns_to_check):
    """
    Get all rows from the DataFrame where at least one of the specified
    columns has a null value.

    :param df: pandas DataFrame
    :param columns_to_check: list of column names to check for null values
    :return: DataFrame containing rows with null values in specified columns
    """

    # Create a boolean mask for rows where any of the specified columns is null
    null_mask = df[columns_to_check].isnull().any(axis=1)

    # Return the rows where the mask is True
    return df[null_mask]
