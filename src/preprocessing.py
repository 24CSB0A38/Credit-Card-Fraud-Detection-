import pandas as pd

def load_data(file_path):
    """
    Loads the credit card fraud detection dataset from a CSV file.
    
    Parameters:
    file_path (str): Path to the CSV file.
    
    Returns:
    pd.DataFrame: The loaded dataset.
    """
    return pd.read_csv(file_path)

def clean_data(df):
    """
    Removes duplicate rows and handles missing values.
    
    Parameters:
    df (pd.DataFrame): The input DataFrame.
    
    Returns:
    tuple: (cleaned DataFrame, dictionary with cleaning details)
    """
    info = {}
    info['original_shape'] = df.shape
    
    # Check for missing values
    missing_count = df.isnull().sum().sum()
    info['missing_values_count'] = missing_count
    
    # Handle missing values if any exist (though creditcard.csv has none)
    if missing_count > 0:
        df = df.dropna()
        
    # Check and remove duplicates
    duplicate_count = df.duplicated().sum()
    info['duplicates_count'] = duplicate_count
    if duplicate_count > 0:
        df = df.drop_duplicates()
        
    info['cleaned_shape'] = df.shape
    return df, info

def verify_class_imbalance(df, target_col='Class'):
    """
    Calculates the counts and percentages of each class to check for imbalance.
    
    Parameters:
    df (pd.DataFrame): The input DataFrame.
    target_col (str): The name of the label column.
    
    Returns:
    dict: A dictionary containing class counts and percentages.
    """
    counts = df[target_col].value_counts()
    percentages = df[target_col].value_counts(normalize=True) * 100
    
    # Handle cases where Class might not contain both 0 and 1 (though expected)
    class_0_count = int(counts.get(0, 0))
    class_0_pct = float(percentages.get(0, 0.0))
    class_1_count = int(counts.get(1, 0))
    class_1_pct = float(percentages.get(1, 0.0))
    
    imbalance_info = {
        0: {"count": class_0_count, "percentage": class_0_pct},
        1: {"count": class_1_count, "percentage": class_1_pct}
    }
    return imbalance_info

def split_features_labels(df, target_col='Class'):
    """
    Splits the dataset into features (X) and labels (y).
    
    Parameters:
    df (pd.DataFrame): The input DataFrame.
    target_col (str): The name of the label column.
    
    Returns:
    tuple: (X, y) where X is features and y is the labels series.
    """
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return X, y
