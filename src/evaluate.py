import time
import numpy as np
from sklearn.model_selection import cross_validate
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report, roc_curve
)

def run_cross_validation(model, X, y, cv=5):
    """
    Performs cv-fold cross-validation and records multiple metrics.
    
    Parameters:
    model: The estimator to evaluate.
    X (pd.DataFrame): Features.
    y (pd.Series): Target labels.
    cv (int): Number of cross-validation folds.
    
    Returns:
    dict: Mean scores for Accuracy, Precision, Recall, and F1.
    """
    scoring = {
        'accuracy': 'accuracy',
        'precision': 'precision',
        'recall': 'recall',
        'f1': 'f1'
    }
    
    # Perform cross-validation
    cv_results = cross_validate(
        model, X, y, 
        cv=cv, 
        scoring=scoring, 
        n_jobs=-1
    )
    
    # Calculate means
    metrics = {
        'mean_accuracy': float(np.mean(cv_results['test_accuracy'])),
        'mean_precision': float(np.mean(cv_results['test_precision'])),
        'mean_recall': float(np.mean(cv_results['test_recall'])),
        'mean_f1': float(np.mean(cv_results['test_f1']))
    }
    
    return metrics

def evaluate_model(model, X_test, y_test):
    """
    Evaluates the model on test data and returns classification metrics.
    
    Parameters:
    model: The trained classifier.
    X_test (pd.DataFrame): Test features.
    y_test (pd.Series): Test labels.
    
    Returns:
    dict: Dictionary containing accuracy, precision, recall, f1, roc_auc, 
          confusion_matrix, classification_report, and roc_curve data.
    """
    y_pred = model.predict(X_test)
    
    # Determine the scores to be used for ROC curve (prob of class 1 or decision values)
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
    else:
        y_prob = model.decision_function(X_test)
        
    metrics = {
        'accuracy': float(accuracy_score(y_test, y_pred)),
        'precision': float(precision_score(y_test, y_pred)),
        'recall': float(recall_score(y_test, y_pred)),
        'f1': float(f1_score(y_test, y_pred)),
        'roc_auc': float(roc_auc_score(y_test, y_prob)),
        'confusion_matrix': confusion_matrix(y_test, y_pred),
        'classification_report': classification_report(y_test, y_pred)
    }
    
    # Compute ROC Curve data
    fpr, tpr, thresholds = roc_curve(y_test, y_prob)
    metrics['roc_curve'] = (fpr, tpr, thresholds)
    
    return metrics

def train_and_time(model, X_train, y_train):
    """
    Fits the model on the training data and measures the execution time.
    
    Parameters:
    model: The classifier to train.
    X_train (pd.DataFrame): Training features.
    y_train (pd.Series): Training labels.
    
    Returns:
    tuple: (trained_model, elapsed_training_time)
    """
    start_time = time.time()
    model.fit(X_train, y_train)
    elapsed_time = time.time() - start_time
    return model, elapsed_time

def predict_and_time(model, X_test):
    """
    Generates predictions using the model and measures prediction time.
    
    Parameters:
    model: The trained classifier.
    X_test (pd.DataFrame): Test features.
    
    Returns:
    tuple: (y_pred, elapsed_prediction_time)
    """
    start_time = time.time()
    y_pred = model.predict(X_test)
    elapsed_time = time.time() - start_time
    return y_pred, elapsed_time
