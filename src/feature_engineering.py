from sklearn.preprocessing import StandardScaler
import pandas as pd

def scale_amount_column(X_train, X_test):
    """
    Standardizes the 'Amount' column using StandardScaler.
    To avoid data leakage, the scaler is fit on the training data 
    and applied to both training and test data.
    
    Parameters:
    X_train (pd.DataFrame): Training features.
    X_test (pd.DataFrame): Test features.
    
    Returns:
    tuple: (X_train_scaled, X_test_scaled, scaler)
    """
    # Create copies to avoid SettingWithCopyWarning
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()
    
    scaler = StandardScaler()
    
    # Fit on training Amount and transform both
    X_train_scaled['Amount'] = scaler.fit_transform(X_train_scaled[['Amount']])
    X_test_scaled['Amount'] = scaler.transform(X_test_scaled[['Amount']])
    
    return X_train_scaled, X_test_scaled, scaler

def drop_unnecessary_columns(X_train, X_test, columns_to_drop=['Time']):
    """
    Drops unnecessary columns (like 'Time') from the feature matrices.
    
    Parameters:
    X_train (pd.DataFrame): Training features.
    X_test (pd.DataFrame): Test features.
    columns_to_drop (list): List of columns to drop.
    
    Returns:
    tuple: (X_train_clean, X_test_clean)
    """
    X_train_clean = X_train.drop(columns=columns_to_drop, errors='ignore')
    X_test_clean = X_test.drop(columns=columns_to_drop, errors='ignore')
    
    return X_train_clean, X_test_clean
