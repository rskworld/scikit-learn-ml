"""
Model Evaluation and Validation with Scikit-learn
==================================================

This module demonstrates various model evaluation and validation techniques:
- Cross-validation (K-Fold, Stratified K-Fold, Leave-One-Out)
- Confusion Matrix
- ROC Curve and AUC
- Precision-Recall Curve
- Learning Curves
- Validation Curves
- Grid Search and Random Search

Author: RSK World
Website: https://rskworld.in
Email: help@rskworld.in
Phone: +91 93305 39277
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer, make_classification
from sklearn.model_selection import (
    train_test_split, cross_val_score, KFold, StratifiedKFold,
    LeaveOneOut, learning_curve, validation_curve, GridSearchCV, RandomizedSearchCV
)
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report,
    roc_curve, roc_auc_score, precision_recall_curve, average_precision_score
)
import seaborn as sns

# Set style for better plots
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


def load_data():
    """Load sample dataset"""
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


def demonstrate_cross_validation(X_train, y_train, model):
    """Demonstrate different cross-validation techniques"""
    print("\n" + "="*60)
    print("CROSS-VALIDATION TECHNIQUES")
    print("="*60)
    
    # K-Fold Cross-Validation
    kfold = KFold(n_splits=5, shuffle=True, random_state=42)
    kfold_scores = cross_val_score(model, X_train, y_train, cv=kfold, scoring='accuracy')
    print(f"\nK-Fold CV (k=5) Scores: {kfold_scores}")
    print(f"Mean: {kfold_scores.mean():.4f} (+/- {kfold_scores.std() * 2:.4f})")
    
    # Stratified K-Fold Cross-Validation
    skfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    skfold_scores = cross_val_score(model, X_train, y_train, cv=skfold, scoring='accuracy')
    print(f"\nStratified K-Fold CV (k=5) Scores: {skfold_scores}")
    print(f"Mean: {skfold_scores.mean():.4f} (+/- {skfold_scores.std() * 2:.4f})")
    
    # Leave-One-Out Cross-Validation (computationally expensive)
    print("\nLeave-One-Out CV (this may take a while)...")
    loo = LeaveOneOut()
    loo_scores = cross_val_score(model, X_train[:100], y_train[:100], cv=loo, scoring='accuracy')
    print(f"LOO CV Scores (first 100 samples): Mean = {loo_scores.mean():.4f}")
    
    return {
        'kfold': kfold_scores,
        'stratified_kfold': skfold_scores,
        'loo': loo_scores
    }


def plot_confusion_matrix(y_test, y_pred, class_names, title="Confusion Matrix"):
    """Plot confusion matrix"""
    cm = confusion_matrix(y_test, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True,
                xticklabels=class_names, yticklabels=class_names)
    plt.title(title)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.show()
    
    return cm


def plot_roc_curve(y_test, y_pred_proba, title="ROC Curve"):
    """Plot ROC curve"""
    fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
    auc = roc_auc_score(y_test, y_pred_proba)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(title)
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
    
    return fpr, tpr, auc


def plot_precision_recall_curve(y_test, y_pred_proba, title="Precision-Recall Curve"):
    """Plot Precision-Recall curve"""
    precision, recall, thresholds = precision_recall_curve(y_test, y_pred_proba)
    avg_precision = average_precision_score(y_test, y_pred_proba)
    
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, color='blue', lw=2,
             label=f'Precision-Recall curve (AP = {avg_precision:.3f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title(title)
    plt.legend(loc="lower left")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
    
    return precision, recall, avg_precision


def plot_learning_curves(estimator, X, y, title="Learning Curves"):
    """Plot learning curves"""
    train_sizes, train_scores, val_scores = learning_curve(
        estimator, X, y, cv=5, n_jobs=-1,
        train_sizes=np.linspace(0.1, 1.0, 10),
        scoring='accuracy'
    )
    
    train_mean = np.mean(train_scores, axis=1)
    train_std = np.std(train_scores, axis=1)
    val_mean = np.mean(val_scores, axis=1)
    val_std = np.std(val_scores, axis=1)
    
    plt.figure(figsize=(10, 6))
    plt.plot(train_sizes, train_mean, 'o-', color='blue', label='Training Score')
    plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.1, color='blue')
    plt.plot(train_sizes, val_mean, 'o-', color='red', label='Validation Score')
    plt.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, alpha=0.1, color='red')
    plt.xlabel('Training Set Size')
    plt.ylabel('Accuracy Score')
    plt.title(title)
    plt.legend(loc="best")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
    
    return train_sizes, train_scores, val_scores


def plot_validation_curves(estimator, X, y, param_name, param_range, title="Validation Curves"):
    """Plot validation curves"""
    train_scores, val_scores = validation_curve(
        estimator, X, y, param_name=param_name, param_range=param_range,
        cv=5, scoring='accuracy', n_jobs=-1
    )
    
    train_mean = np.mean(train_scores, axis=1)
    train_std = np.std(train_scores, axis=1)
    val_mean = np.mean(val_scores, axis=1)
    val_std = np.std(val_scores, axis=1)
    
    plt.figure(figsize=(10, 6))
    plt.plot(param_range, train_mean, 'o-', color='blue', label='Training Score')
    plt.fill_between(param_range, train_mean - train_std, train_mean + train_std, alpha=0.1, color='blue')
    plt.plot(param_range, val_mean, 'o-', color='red', label='Validation Score')
    plt.fill_between(param_range, val_mean - val_std, val_mean + val_std, alpha=0.1, color='red')
    plt.xlabel(param_name)
    plt.ylabel('Accuracy Score')
    plt.title(title)
    plt.legend(loc="best")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
    
    return train_scores, val_scores


def grid_search_hyperparameters(X_train, y_train, model, param_grid):
    """Perform Grid Search for hyperparameter tuning"""
    print("\n" + "="*60)
    print("GRID SEARCH FOR HYPERPARAMETER TUNING")
    print("="*60)
    
    grid_search = GridSearchCV(
        model, param_grid, cv=5, scoring='accuracy', n_jobs=-1, verbose=1
    )
    grid_search.fit(X_train, y_train)
    
    print(f"\nBest parameters: {grid_search.best_params_}")
    print(f"Best cross-validation score: {grid_search.best_score_:.4f}")
    print(f"Best estimator: {grid_search.best_estimator_}")
    
    return grid_search


def random_search_hyperparameters(X_train, y_train, model, param_distributions, n_iter=20):
    """Perform Random Search for hyperparameter tuning"""
    print("\n" + "="*60)
    print("RANDOM SEARCH FOR HYPERPARAMETER TUNING")
    print("="*60)
    
    random_search = RandomizedSearchCV(
        model, param_distributions, n_iter=n_iter, cv=5,
        scoring='accuracy', n_jobs=-1, random_state=42, verbose=1
    )
    random_search.fit(X_train, y_train)
    
    print(f"\nBest parameters: {random_search.best_params_}")
    print(f"Best cross-validation score: {random_search.best_score_:.4f}")
    print(f"Best estimator: {random_search.best_estimator_}")
    
    return random_search


def comprehensive_evaluation(y_test, y_pred, y_pred_proba, class_names):
    """Perform comprehensive model evaluation"""
    print("\n" + "="*60)
    print("COMPREHENSIVE MODEL EVALUATION")
    print("="*60)
    
    # Basic metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    print(f"\nBasic Metrics:")
    print(f"  Accuracy:  {accuracy:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1 Score:  {f1:.4f}")
    
    # Classification report
    print(f"\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=class_names))
    
    # Confusion matrix
    cm = plot_confusion_matrix(y_test, y_pred, class_names)
    
    # ROC curve
    fpr, tpr, auc = plot_roc_curve(y_test, y_pred_proba)
    print(f"\nROC AUC Score: {auc:.4f}")
    
    # Precision-Recall curve
    precision_curve, recall_curve, avg_precision = plot_precision_recall_curve(y_test, y_pred_proba)
    print(f"Average Precision Score: {avg_precision:.4f}")
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'auc': auc,
        'avg_precision': avg_precision,
        'confusion_matrix': cm
    }


def main():
    """Main function to run all evaluation examples"""
    print("="*60)
    print("MODEL EVALUATION AND VALIDATION WITH SCIKIT-LEARN")
    print("="*60)
    print("\nAuthor: RSK World")
    print("Website: https://rskworld.in")
    print("Email: help@rskworld.in")
    print("Phone: +91 93305 39277")
    print("="*60)
    
    # Load and prepare data
    print("\nLoading dataset...")
    X, y, class_names = load_data()
    print(f"Dataset shape: {X.shape}")
    print(f"Classes: {class_names}")
    
    X_train, X_test, y_train, y_test, scaler = prepare_data(X, y)
    
    # Train a model
    print("\nTraining Logistic Regression model...")
    model = LogisticRegression(random_state=42, max_iter=1000)
    model.fit(X_train, y_train)
    
    # Make predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Cross-validation
    cv_results = demonstrate_cross_validation(X_train, y_train, model)
    
    # Comprehensive evaluation
    eval_results = comprehensive_evaluation(y_test, y_pred, y_pred_proba, class_names)
    
    # Learning curves
    print("\n" + "="*60)
    print("LEARNING CURVES")
    print("="*60)
    plot_learning_curves(model, X_train, y_train, "Learning Curves - Logistic Regression")
    
    # Validation curves (for different models)
    print("\n" + "="*60)
    print("VALIDATION CURVES")
    print("="*60)
    
    # For Random Forest
    rf_model = RandomForestClassifier(random_state=42)
    plot_validation_curves(
        rf_model, X_train, y_train,
        param_name='n_estimators',
        param_range=[10, 50, 100, 200, 300],
        title="Validation Curves - Random Forest (n_estimators)"
    )
    
    # For SVM
    svm_model = SVC(random_state=42)
    plot_validation_curves(
        svm_model, X_train, y_train,
        param_name='C',
        param_range=[0.1, 1, 10, 100, 1000],
        title="Validation Curves - SVM (C parameter)"
    )
    
    # Hyperparameter tuning
    # Grid Search for Logistic Regression
    lr_param_grid = {
        'C': [0.001, 0.01, 0.1, 1, 10, 100],
        'penalty': ['l1', 'l2'],
        'solver': ['liblinear', 'lbfgs']
    }
    grid_search = grid_search_hyperparameters(
        X_train, y_train,
        LogisticRegression(random_state=42, max_iter=1000),
        lr_param_grid
    )
    
    # Random Search for Random Forest
    rf_param_dist = {
        'n_estimators': [50, 100, 200, 300],
        'max_depth': [3, 5, 7, 10, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    }
    random_search = random_search_hyperparameters(
        X_train, y_train,
        RandomForestClassifier(random_state=42),
        rf_param_dist,
        n_iter=20
    )
    
    # Evaluate best models
    print("\n" + "="*60)
    print("EVALUATING BEST MODELS FROM HYPERPARAMETER TUNING")
    print("="*60)
    
    # Best Logistic Regression
    best_lr = grid_search.best_estimator_
    best_lr_pred = best_lr.predict(X_test)
    best_lr_pred_proba = best_lr.predict_proba(X_test)[:, 1]
    print("\nBest Logistic Regression:")
    comprehensive_evaluation(y_test, best_lr_pred, best_lr_pred_proba, class_names)
    
    # Best Random Forest
    best_rf = random_search.best_estimator_
    best_rf_pred = best_rf.predict(X_test)
    best_rf_pred_proba = best_rf.predict_proba(X_test)[:, 1]
    print("\nBest Random Forest:")
    comprehensive_evaluation(y_test, best_rf_pred, best_rf_pred_proba, class_names)
    
    print("\n" + "="*60)
    print("MODEL EVALUATION ANALYSIS COMPLETE")
    print("="*60)


if __name__ == "__main__":
    main()

