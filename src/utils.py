import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

def plot_confusion_matrix(cm, save_path, model_name=""):
    """
    Plots a confusion matrix heatmap and saves it as an image.
    
    Parameters:
    cm (np.ndarray): Confusion matrix array.
    save_path (str): File path where the image will be saved.
    model_name (str): Name of the model (for the plot title).
    """
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues', 
        xticklabels=['Legitimate', 'Fraud'], 
        yticklabels=['Legitimate', 'Fraud']
    )
    plt.title(f'Confusion Matrix - {model_name}', fontsize=14, fontweight='bold', pad=15)
    plt.ylabel('Actual Class', fontsize=12)
    plt.xlabel('Predicted Class', fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

def plot_roc_curve(fpr, tpr, roc_auc, save_path, model_name=""):
    """
    Plots the Receiver Operating Characteristic (ROC) curve and saves it as an image.
    
    Parameters:
    fpr (np.ndarray): False Positive Rates.
    tpr (np.ndarray): True Positive Rates.
    roc_auc (float): ROC Area Under the Curve score.
    save_path (str): File path where the image will be saved.
    model_name (str): Name of the model (for the plot title).
    """
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC Curve (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (1 - Specificity)', fontsize=12)
    plt.ylabel('True Positive Rate (Sensitivity)', fontsize=12)
    plt.title(f'ROC Curve - {model_name}', fontsize=14, fontweight='bold', pad=15)
    plt.legend(loc="lower right", fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

def predict_transaction(model, scaler, transaction, features_list):
    """
    Predicts whether a single transaction is Fraud or Legitimate.
    
    Parameters:
    model: Trained classifier (LogisticRegression or RandomForestClassifier).
    scaler: Trained StandardScaler used for scaling the Amount.
    transaction (dict, pd.Series, or pd.DataFrame): Data of the transaction to predict.
    features_list (list): The list of feature names expected by the model in the correct order.
    
    Returns:
    dict: A dictionary containing the text prediction, class label (0/1), 
          and fraud probability (if available).
    """
    # Convert input to DataFrame if it's a dict or Series
    if isinstance(transaction, dict):
        df = pd.DataFrame([transaction])
    elif isinstance(transaction, pd.Series):
        df = pd.DataFrame([transaction])
    else:
        df = transaction.copy()
        
    # Scale 'Amount' if it exists in the input
    if 'Amount' in df.columns:
        df['Amount'] = scaler.transform(df[['Amount']])
        
    # Filter and reorder columns to match the features expected by the model
    df_model = df[features_list]
    
    # Generate prediction
    pred = model.predict(df_model)[0]
    
    # Calculate probability if possible
    prob = None
    if hasattr(model, "predict_proba"):
        prob = model.predict_proba(df_model)[0][1]
        
    result = "Fraud" if pred == 1 else "Legitimate"
    
    return {
        "prediction": result,
        "class_label": int(pred),
        "fraud_probability": float(prob) if prob is not None else None
    }
