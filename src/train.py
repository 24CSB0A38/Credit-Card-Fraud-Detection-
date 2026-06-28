from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

def split_train_test(X, y, test_size=0.2, random_state=42):
    """
    Splits features and labels into training and testing sets.
    Uses stratified splitting because the dataset is highly imbalanced.
    
    Parameters:
    X (pd.DataFrame): Feature columns.
    y (pd.Series): Target column.
    test_size (float): Proportion of the dataset to include in the test split.
    random_state (int): Seed for reproducibility.
    
    Returns:
    tuple: (X_train, X_test, y_train, y_test)
    """
    return train_test_split(
        X, y, 
        test_size=test_size, 
        random_state=random_state, 
        stratify=y
    )

def train_logistic_regression(X_train, y_train, C=1.0, penalty='l2', solver='liblinear', random_state=42):
    """
    Trains a Logistic Regression classifier on the training data.
    
    Parameters:
    X_train (pd.DataFrame): Training features.
    y_train (pd.Series): Training labels.
    C (float): Inverse of regularization strength.
    penalty (str): Regularization norm ('l1' or 'l2').
    solver (str): Algorithm to use in the optimization problem.
    random_state (int): Seed for reproducibility.
    
    Returns:
    LogisticRegression: The trained model.
    """
    model = LogisticRegression(C=C, penalty=penalty, solver=solver, random_state=random_state)
    model.fit(X_train, y_train)
    return model

def train_random_forest(X_train, y_train, n_estimators=100, max_depth=None, min_samples_split=2, random_state=42, n_jobs=-1):
    """
    Trains a Random Forest classifier on the training data.
    
    Parameters:
    X_train (pd.DataFrame): Training features.
    y_train (pd.Series): Training labels.
    n_estimators (int): The number of trees in the forest.
    max_depth (int): The maximum depth of the tree.
    min_samples_split (int): The minimum number of samples required to split an internal node.
    random_state (int): Seed for reproducibility.
    n_jobs (int): Number of jobs to run in parallel.
    
    Returns:
    RandomForestClassifier: The trained model.
    """
    model = RandomForestClassifier(
        n_estimators=n_estimators, 
        max_depth=max_depth, 
        min_samples_split=min_samples_split, 
        random_state=random_state,
        n_jobs=n_jobs
    )
    model.fit(X_train, y_train)
    return model

def tune_logistic_regression(X_train, y_train, cv=5, scoring='f1'):
    """
    Tunes Logistic Regression hyperparameters using GridSearchCV.
    Uses 'liblinear' solver to support both L1 and L2 penalties.
    
    Parameters:
    X_train (pd.DataFrame): Training features.
    y_train (pd.Series): Training labels.
    cv (int): Number of cross-validation folds.
    scoring (str): Metric to optimize.
    
    Returns:
    GridSearchCV: The fitted search object containing results.
    """
    param_grid = {
        'C': [0.01, 0.1, 1.0, 10.0],
        'penalty': ['l1', 'l2']
    }
    lr = LogisticRegression(solver='liblinear', random_state=42)
    grid_search = GridSearchCV(
        estimator=lr,
        param_grid=param_grid,
        cv=cv,
        scoring=scoring,
        n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    return grid_search

def tune_random_forest(X_train, y_train, cv=5, scoring='f1'):
    """
    Tunes Random Forest Classifier hyperparameters using GridSearchCV.
    Keeps search space small to run quickly.
    
    Parameters:
    X_train (pd.DataFrame): Training features.
    y_train (pd.Series): Training labels.
    cv (int): Number of cross-validation folds.
    scoring (str): Metric to optimize.
    
    Returns:
    GridSearchCV: The fitted search object containing results.
    """
    param_grid = {
        'n_estimators': [50, 100],
        'max_depth': [5, 10],
        'min_samples_split': [2, 5]
    }
    rf = RandomForestClassifier(random_state=42, n_jobs=-1)
    grid_search = GridSearchCV(
        estimator=rf,
        param_grid=param_grid,
        cv=cv,
        scoring=scoring,
        n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    return grid_search
