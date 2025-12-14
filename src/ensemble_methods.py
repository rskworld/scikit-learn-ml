"""
Ensemble Methods with Scikit-learn
====================================

This module demonstrates various ensemble learning techniques:
- Voting Classifier
- Bagging Classifier
- AdaBoost
- Gradient Boosting
- XGBoost (if available)
- Stacking

Author: RSK World
Website: https://rskworld.in
Email: help@rskworld.in
Phone: +91 93305 39277
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer, make_classification
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import (
    VotingClassifier, BaggingClassifier, AdaBoostClassifier,
    GradientBoostingClassifier, RandomForestClassifier, StackingClassifier
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    roc_auc_score, roc_curve
)
import seaborn as sns

# Try to import XGBoost
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("XGBoost not available. Install with: pip install xgboost")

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


def train_voting_classifier(X_train, X_test, y_train, y_test):
    """Train Voting Classifier"""
    print("\n" + "="*60)
    print("VOTING CLASSIFIER")
    print("="*60)
    
    # Create base estimators
    estimators = [
        ('lr', LogisticRegression(random_state=42, max_iter=1000)),
        ('rf', RandomForestClassifier(n_estimators=50, random_state=42)),
        ('svm', SVC(probability=True, random_state=42))
    ]
    
    model = VotingClassifier(estimators=estimators, voting='soft')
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


def train_bagging_classifier(X_train, X_test, y_train, y_test):
    """Train Bagging Classifier"""
    print("\n" + "="*60)
    print("BAGGING CLASSIFIER")
    print("="*60)
    
    base_estimator = DecisionTreeClassifier(random_state=42)
    model = BaggingClassifier(
        base_estimator=base_estimator,
        n_estimators=50,
        random_state=42
    )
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


def train_adaboost(X_train, X_test, y_train, y_test):
    """Train AdaBoost Classifier"""
    print("\n" + "="*60)
    print("ADABOOST CLASSIFIER")
    print("="*60)
    
    model = AdaBoostClassifier(
        n_estimators=50,
        random_state=42
    )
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


def train_gradient_boosting(X_train, X_test, y_train, y_test):
    """Train Gradient Boosting Classifier"""
    print("\n" + "="*60)
    print("GRADIENT BOOSTING CLASSIFIER")
    print("="*60)
    
    model = GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3,
        random_state=42
    )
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


def train_xgboost(X_train, X_test, y_train, y_test):
    """Train XGBoost Classifier"""
    if not XGBOOST_AVAILABLE:
        print("\nXGBoost is not available. Skipping...")
        return None, None, None
    
    print("\n" + "="*60)
    print("XGBOOST CLASSIFIER")
    print("="*60)
    
    model = xgb.XGBClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3,
        random_state=42,
        eval_metric='logloss'
    )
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


def train_stacking_classifier(X_train, X_test, y_train, y_test):
    """Train Stacking Classifier"""
    print("\n" + "="*60)
    print("STACKING CLASSIFIER")
    print("="*60)
    
    # Base estimators
    base_estimators = [
        ('lr', LogisticRegression(random_state=42, max_iter=1000)),
        ('rf', RandomForestClassifier(n_estimators=50, random_state=42)),
        ('svm', SVC(probability=True, random_state=42))
    ]
    
    # Final estimator
    final_estimator = LogisticRegression(random_state=42, max_iter=1000)
    
    model = StackingClassifier(
        estimators=base_estimators,
        final_estimator=final_estimator,
        cv=5
    )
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


def plot_comparison(models_results, y_test):
    """Compare all ensemble methods"""
    accuracies = {}
    roc_data = {}
    
    for name, (_, y_pred, y_pred_proba) in models_results.items():
        if y_pred is not None:
            accuracies[name] = accuracy_score(y_test, y_pred)
            if y_pred_proba is not None:
                roc_data[name] = y_pred_proba
    
    # Plot accuracy comparison
    plt.figure(figsize=(12, 6))
    models = list(accuracies.keys())
    scores = list(accuracies.values())
    
    bars = plt.bar(models, scores, color=sns.color_palette("husl", len(models)))
    plt.ylabel('Accuracy')
    plt.title('Ensemble Methods Comparison - Accuracy Scores')
    plt.xticks(rotation=45, ha='right')
    plt.ylim([0, 1])
    plt.grid(True, alpha=0.3, axis='y')
    
    for bar, score in zip(bars, scores):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{score:.3f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.show()
    
    # Plot ROC curves
    if roc_data:
        plt.figure(figsize=(10, 8))
        for name, y_pred_proba in roc_data.items():
            fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
            auc = roc_auc_score(y_test, y_pred_proba)
            plt.plot(fpr, tpr, label=f'{name} (AUC = {auc:.3f})', linewidth=2)
        
        plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curves - Ensemble Methods')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
    
    return accuracies


def main():
    """Main function to run all ensemble examples"""
    print("="*60)
    print("ENSEMBLE METHODS WITH SCIKIT-LEARN")
    print("="*60)
    print("\nAuthor: RSK World")
    print("Website: https://rskworld.in")
    print("Email: help@rskworld.in")
    print("Phone: +91 93305 39277")
    print("="*60)
    
    # Load data
    print("\nLoading dataset...")
    X, y, target_names = load_data()
    print(f"Dataset shape: {X.shape}")
    print(f"Classes: {target_names}")
    
    # Prepare data
    X_train, X_test, y_train, y_test, scaler = prepare_data(X, y)
    
    # Train ensemble models
    models_results = {}
    
    # Voting Classifier
    voting_model, voting_pred, voting_proba = train_voting_classifier(
        X_train, X_test, y_train, y_test
    )
    models_results['Voting'] = (voting_model, voting_pred, voting_proba)
    
    # Bagging Classifier
    bagging_model, bagging_pred, bagging_proba = train_bagging_classifier(
        X_train, X_test, y_train, y_test
    )
    models_results['Bagging'] = (bagging_model, bagging_pred, bagging_proba)
    
    # AdaBoost
    adaboost_model, adaboost_pred, adaboost_proba = train_adaboost(
        X_train, X_test, y_train, y_test
    )
    models_results['AdaBoost'] = (adaboost_model, adaboost_pred, adaboost_proba)
    
    # Gradient Boosting
    gb_model, gb_pred, gb_proba = train_gradient_boosting(
        X_train, X_test, y_train, y_test
    )
    models_results['Gradient Boosting'] = (gb_model, gb_pred, gb_proba)
    
    # XGBoost
    xgb_model, xgb_pred, xgb_proba = train_xgboost(
        X_train, X_test, y_train, y_test
    )
    if xgb_model is not None:
        models_results['XGBoost'] = (xgb_model, xgb_pred, xgb_proba)
    
    # Stacking Classifier
    stacking_model, stacking_pred, stacking_proba = train_stacking_classifier(
        X_train, X_test, y_train, y_test
    )
    models_results['Stacking'] = (stacking_model, stacking_pred, stacking_proba)
    
    # Visualizations
    print("\n" + "="*60)
    print("GENERATING VISUALIZATIONS")
    print("="*60)
    
    accuracies = plot_comparison(models_results, y_test)
    
    print("\n" + "="*60)
    print("ENSEMBLE METHODS ANALYSIS COMPLETE")
    print("="*60)
    print("\nBest Model:", max(accuracies, key=accuracies.get))
    print("Best Accuracy:", max(accuracies.values()))


if __name__ == "__main__":
    main()

