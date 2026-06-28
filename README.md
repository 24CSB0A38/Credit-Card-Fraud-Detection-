# Credit Card Fraud Detection

A clean, production-oriented, and resume-ready machine learning project designed to identify fraudulent credit card transactions using supervised learning techniques. This project implements standard data preprocessing, exploratory data analysis (EDA), feature engineering, and model training/evaluation using both **Logistic Regression** and **Random Forest Classifiers**.

## Project Objectives

*   **Supervised Classification:** Train and evaluate binary classification models to detect anomalous, fraudulent transactions.
*   **Data Wrangling & Cleaning:** Handle missing values, duplicate entries, and visualize class imbalance.
*   **Feature Engineering:** Scale numeric fields to prevent gradient descent instability and apply domain-informed column dropping.
*   **Hyperparameter Tuning:** Run Grid Search Cross-Validation (`GridSearchCV`) to optimize decision boundaries and tree depths.
*   **Imbalanced Evaluation:** Apply robust evaluation metrics (Precision, Recall, F1-Score, ROC-AUC) suited for highly skewed datasets rather than simple accuracy.

---

## Dataset

We use the publicly available **Kaggle Credit Card Fraud Detection Dataset** (`creditcard.csv`).
*   **Content:** Anonymized credit card transactions made by European cardholders in September 2013.
*   **Size:** 284,807 transactions.
*   **Imbalance:** Extremely imbalanced with only 492 fraudulent transactions (0.172% of the dataset). After duplicate removal, the clean dataset contains 283,253 genuine and 473 fraudulent transactions (0.167% fraud).
*   **Features:** Features `V1` through `V28` are numerical principal components obtained via Principal Component Analysis (PCA). The only features which have not been transformed with PCA are `Time` and `Amount`.

---

## Technologies Used

This project relies entirely on core Python data science libraries:
*   **Python 3**
*   **Pandas** (Data manipulation and analysis)
*   **NumPy** (Scientific computing and arrays)
*   **Matplotlib** & **Seaborn** (Exploratory visualization and plotting)
*   **Scikit-Learn** (Model building, split, cross-validation, tuning, and metrics)
*   **Jupyter Notebook** (Main execution environment)

---

## Project Structure

```text
Credit-Card-Fraud-Detection/
│
├── data/
│   └── creditcard.csv                 # Raw dataset (Git ignored)
│
├── notebooks/
│   └── Credit_Card_Fraud_Detection.ipynb  # Main executed Jupyter Notebook
│
├── src/
│   ├── preprocessing.py               # Ingestion, duplication cleaning, class imbalance checks
│   ├── feature_engineering.py         # StandardScaler scaling for Amount, column dropping
│   ├── train.py                       # Stratified splitting, model training, hyperparameter tuning
│   ├── evaluate.py                    # Cross-validation wrappers, metric calculations, timing
│   └── utils.py                       # Matplotlib plotting helpers and Predict transaction demo
│
├── images/                            # Saved EDA and Evaluation plots (referenced in README)
│   ├── class_distribution.png
│   ├── correlation_heatmap.png
│   ├── amount_distribution_raw.png
│   ├── amount_distribution_log.png
│   ├── fraud_amount_distribution.png
│   ├── amount_boxplot.png
│   ├── pca_scatter.png
│   ├── confusion_matrix_lr.png
│   ├── confusion_matrix_rf.png
│   ├── roc_curve_lr.png
│   └── roc_curve_rf.png
│
├── requirements.txt                   # Dependency checklist
│
├── README.md                          # Professional project documentation
│
└── .gitignore                         # Local environmental ignores
```

---

## Installation & Setup

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/24CSB0A38/Credit-Card-Fraud-Detection-.git
    cd Credit-Card-Fraud-Detection-
    ```

2.  **Install dependencies:**
    Ensure you have python3 and pip installed, then run:
    ```bash
    pip install -r requirements.txt
    ```

3.  **Download the dataset:**
    Create a `data` directory and download the CSV dataset (if not already local):
    ```bash
    mkdir -p data
    curl -L -o data/creditcard.csv https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv
    ```

---

## How to Run

To run the pipeline and generate the model comparison in Jupyter:

```bash
jupyter notebook notebooks/Credit_Card_Fraud_Detection.ipynb
```
Or execute the entire notebook directly from the command line:
```bash
python3 -m nbconvert --to notebook --execute notebooks/Credit_Card_Fraud_Detection.ipynb --inplace
```

---

## Machine Learning Workflow

1.  **Exploratory Data Analysis (EDA):** Visualized class distribution, feature correlations, and amount distributions.
2.  **Data Preprocessing:** Checked missing values, removed duplicate transactions, and split features/targets.
3.  **Feature Engineering:**
    *   **Scaling:** Standardized the `Amount` column with `StandardScaler` to put it on the same scale as PCA features.
    *   **Time Column:** Dropped the raw `Time` column as it is an arbitrary sequential counter that can cause overfitting.
4.  **Train-Test Split:** Split the clean dataset into an 80% training set and a 20% test set using **stratification** to preserve the minority class ratio.
5.  **Hyperparameter Tuning:** Ran `GridSearchCV` (5-fold cross-validation) to optimize parameters:
    *   **Logistic Regression:** Tuned `C` and `penalty`.
    *   **Random Forest:** Tuned `n_estimators`, `max_depth`, and `min_samples_split`.
6.  **Cross-Validation:** Ran 5-fold CV to evaluate overall generalizability.
7.  **Evaluation:** Analyzed Confusion Matrices, classification reports, and plotted Receiver Operating Characteristic (ROC) Curves.

---

## Results & Model Comparison

Below is the summary of results obtained on the held-out test set (20% of data):

| Metric | Logistic Regression (Tuned) | Random Forest (Tuned) |
| :--- | :---: | :---: |
| **Accuracy** | 99.91% | 99.95% |
| **Precision** | 84.62% | 98.59% |
| **Recall (Sensitivity)** | 57.89% | 73.68% |
| **F1-Score** | 68.75% | 84.34% |
| **ROC-AUC** | 95.53% | 96.41% |
| **Training Time** | ~1.99 seconds | ~17.75 seconds |
| **Prediction Time** | ~0.0015 seconds | ~0.0301 seconds |

### Key Takeaways:
*   **The Power of F1-Score & Recall:** Because fraud transactions are so rare (0.167%), the baseline accuracy of 99.9% is misleading. Random Forest is the superior model because it achieves an **F1-Score of 84.34%** and a **Recall of 73.68%** (compared to Logistic Regression's 68.75% F1 and 57.89% Recall). This means Random Forest successfully detects 73.68% of fraud instances on unseen test data with minimal false positives.
*   **Efficiency vs. Performance Trade-off:** Logistic Regression is significantly faster to train (~2s vs ~18s) and predict (~1.5ms vs ~30ms). However, for credit card fraud detection, undetected fraud results in heavy financial losses, making the higher recall of **Random Forest Classifier** the preferred choice for deployment.

---

## Key Visualizations

All plots are generated during notebook execution and saved to the `images/` directory.

### 1. Class Distribution
Shows the massive imbalance where legitimate transactions make up 99.83% of the dataset.
![Class Distribution](images/class_distribution.png)

### 2. Feature Interaction (V14 vs V17)
Shows how spatial clustering separating fraud (red) from legitimate (blue) makes linear and non-linear classification possible.
![Feature Scatter](images/pca_scatter.png)

### 3. Confusion Matrix Comparison
*   **Logistic Regression (Left):** Missed 40 fraud transactions.
*   **Random Forest (Right):** Missed only 25 fraud transactions and flagged only 1 false positive.
<table>
  <tr>
    <td><img src="images/confusion_matrix_lr.png" width="400" alt="LR Confusion Matrix" /></td>
    <td><img src="images/confusion_matrix_rf.png" width="400" alt="RF Confusion Matrix" /></td>
  </tr>
</table>

### 4. ROC Curve Comparison
ROC Curves demonstrate high discriminative power for both models, with Random Forest achieving a slightly higher Area Under Curve (AUC = 0.9641).
<table>
  <tr>
    <td><img src="images/roc_curve_lr.png" width="400" alt="LR ROC Curve" /></td>
    <td><img src="images/roc_curve_rf.png" width="400" alt="RF ROC Curve" /></td>
  </tr>
</table>

---

## Future Improvements

*   **Synthetic Minority Over-sampling Technique (SMOTE):** Balance the training dataset using over-sampling before fitting the classifiers.
*   **Anomaly Detection Algorithms:** Explore unsupervised learning techniques (e.g., Isolation Forest, One-Class SVM) to detect fraud without label dependency.
*   **Feature Engineering:** Introduce time-of-day conversion to leverage the `Time` feature.
