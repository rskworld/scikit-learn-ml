"""
Classification Algorithms with Scikit-learn
===========================================

This module demonstrates various classification algorithms including:
- Logistic Regression
- Support Vector Machine (SVM)
- Random Forest
- K-Nearest Neighbors (KNN)
- Naive Bayes
- Decision Tree

Author: RSK World
Website: https://rskworld.in
Email: help@rskworld.in
Phone: +91 93305 39277
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification, load_iris, load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    roc_auc_score, roc_curve, precision_recall_curve
)
import seaborn as sns

# Set style for better plots
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


def load_sample_data():
    """Load sample classification dataset"""
    # Using breast cancer dataset
    data = load_breast_cancer()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target, name='target')
    return X, y, data.target_names


def prepare_data(X, y, test_size=0.2, random_state=42):
    """Split and scale the data"""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler


def train_logistic_regression(X_train, X_test, y_train, y_test):
    """Train and evaluate Logistic Regression"""
    print("\n" + "="*60)
    print("LOGISTIC REGRESSION")
    print("="*60)
    
    model = LogisticRegression(random_state=42, max_iter=1000)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy:.4f}")
    print(f"\nClassification Report:\n{classification_report(y_test, y_pred)}")
    
    # Cross-validation
    cv_scores = cross_val_score(model, X_train, y_train, cv=5)
    print(f"Cross-validation scores: {cv_scores}")
    print(f"Mean CV score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    return model, y_pred, y_pred_proba


def train_svm(X_train, X_test, y_train, y_test):
    """Train and evaluate Support Vector Machine"""
    print("\n" + "="*60)
    print("SUPPORT VECTOR MACHINE (SVM)")
    print("="*60)
    
    model = SVC(kernel='rbf', probability=True, random_state=42)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy:.4f}")
    print(f"\nClassification Report:\n{classification_report(y_test, y_pred)}")
    
    cv_scores = cross_val_score(model, X_train, y_train, cv=5)
    print(f"Cross-validation scores: {cv_scores}")
    print(f"Mean CV score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    return model, y_pred, y_pred_proba


def train_random_forest(X_train, X_test, y_train, y_test):
    """Train and evaluate Random Forest"""
    print("\n" + "="*60)
    print("RANDOM FOREST")
    print("="*60)
    
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy:.4f}")
    print(f"\nClassification Report:\n{classification_report(y_test, y_pred)}")
    
    # Feature importance
    feature_importance = pd.Series(
        model.feature_importances_,
        index=range(X_train.shape[1])
    ).sort_values(ascending=False)
    print(f"\nTop 5 Most Important Features:\n{feature_importance.head()}")
    
    cv_scores = cross_val_score(model, X_train, y_train, cv=5)
    print(f"\nCross-validation scores: {cv_scores}")
    print(f"Mean CV score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    return model, y_pred, y_pred_proba


def train_knn(X_train, X_test, y_train, y_test):
    """Train and evaluate K-Nearest Neighbors"""
    print("\n" + "="*60)
    print("K-NEAREST NEIGHBORS (KNN)")
    print("="*60)
    
    model = KNeighborsClassifier(n_neighbors=5)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy:.4f}")
    print(f"\nClassification Report:\n{classification_report(y_test, y_pred)}")
    
    cv_scores = cross_val_score(model, X_train, y_train, cv=5)
    print(f"Cross-validation scores: {cv_scores}")
    print(f"Mean CV score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    return model, y_pred, y_pred_proba


def train_naive_bayes(X_train, X_test, y_train, y_test):
    """Train and evaluate Naive Bayes"""
    print("\n" + "="*60)
    print("NAIVE BAYES")
    print("="*60)
    
    model = GaussianNB()
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy:.4f}")
    print(f"\nClassification Report:\n{classification_report(y_test, y_pred)}")
    
    cv_scores = cross_val_score(model, X_train, y_train, cv=5)
    print(f"Cross-validation scores: {cv_scores}")
    print(f"Mean CV score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    return model, y_pred, y_pred_proba


def train_decision_tree(X_train, X_test, y_train, y_test):
    """Train and evaluate Decision Tree"""
    print("\n" + "="*60)
    print("DECISION TREE")
    print("="*60)
    
    model = DecisionTreeClassifier(random_state=42, max_depth=5)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy:.4f}")
    print(f"\nClassification Report:\n{classification_report(y_test, y_pred)}")
    
    cv_scores = cross_val_score(model, X_train, y_train, cv=5)
    print(f"Cross-validation scores: {cv_scores}")
    print(f"Mean CV score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    return model, y_pred, y_pred_proba


def plot_confusion_matrix(y_test, y_pred, title="Confusion Matrix"):
    """Plot confusion matrix"""
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.title(title)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.show()


def plot_roc_curves(models_results, y_test):
    """Plot ROC curves for multiple models"""
    plt.figure(figsize=(10, 8))
    
    for name, y_pred_proba in models_results.items():
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        auc = roc_auc_score(y_test, y_pred_proba)
        plt.plot(fpr, tpr, label=f'{name} (AUC = {auc:.3f})', linewidth=2)
    
    plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves Comparison')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def compare_models(models_results, y_test):
    """Compare model accuracies"""
    accuracies = {name: accuracy_score(y_test, y_pred) 
                  for name, (_, y_pred, _) in models_results.items()}
    
    plt.figure(figsize=(10, 6))
    models = list(accuracies.keys())
    scores = list(accuracies.values())
    
    bars = plt.bar(models, scores, color=sns.color_palette("husl", len(models)))
    plt.ylabel('Accuracy')
    plt.title('Model Comparison - Accuracy Scores')
    plt.xticks(rotation=45, ha='right')
    plt.ylim([0, 1])
    
    # Add value labels on bars
    for bar, score in zip(bars, scores):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{score:.3f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.show()
    
    return accuracies


def main():
    """Main function to run all classification examples"""
    print("="*60)
    print("CLASSIFICATION ALGORITHMS WITH SCIKIT-LEARN")
    print("="*60)
    print("\nAuthor: RSK World")
    print("Website: https://rskworld.in")
    print("Email: help@rskworld.in")
    print("Phone: +91 93305 39277")
    print("="*60)
    
    # Load data
    print("\nLoading dataset...")
    X, y, target_names = load_sample_data()
    print(f"Dataset shape: {X.shape}")
    print(f"Target classes: {target_names}")
    print(f"Class distribution:\n{y.value_counts()}")
    
    # Prepare data
    X_train, X_test, y_train, y_test, scaler = prepare_data(X, y)
    
    # Train models
    models_results = {}
    
    # Logistic Regression
    lr_model, lr_pred, lr_proba = train_logistic_regression(
        X_train, X_test, y_train, y_test
    )
    models_results['Logistic Regression'] = (lr_model, lr_pred, lr_proba)
    
    # SVM
    svm_model, svm_pred, svm_proba = train_svm(
        X_train, X_test, y_train, y_test
    )
    models_results['SVM'] = (svm_model, svm_pred, svm_proba)
    
    # Random Forest
    rf_model, rf_pred, rf_proba = train_random_forest(
        X_train, X_test, y_train, y_test
    )
    models_results['Random Forest'] = (rf_model, rf_pred, rf_proba)
    
    # KNN
    knn_model, knn_pred, knn_proba = train_knn(
        X_train, X_test, y_train, y_test
    )
    models_results['KNN'] = (knn_model, knn_pred, knn_proba)
    
    # Naive Bayes
    nb_model, nb_pred, nb_proba = train_naive_bayes(
        X_train, X_test, y_train, y_test
    )
    models_results['Naive Bayes'] = (nb_model, nb_pred, nb_proba)
    
    # Decision Tree
    dt_model, dt_pred, dt_proba = train_decision_tree(
        X_train, X_test, y_train, y_test
    )
    models_results['Decision Tree'] = (dt_model, dt_pred, dt_proba)
    
    # Visualizations
    print("\n" + "="*60)
    print("GENERATING VISUALIZATIONS")
    print("="*60)
    
    # Compare models
    accuracies = compare_models(models_results, y_test)
    
    # ROC curves
    roc_data = {name: proba for name, (_, _, proba) in models_results.items()}
    plot_roc_curves(roc_data, y_test)
    
    print("\n" + "="*60)
    print("CLASSIFICATION ANALYSIS COMPLETE")
    print("="*60)
    print("\nBest Model:", max(accuracies, key=accuracies.get))
    print("Best Accuracy:", max(accuracies.values()))


if __name__ == "__main__":
    main()

