"""
Regression Models with Scikit-learn
====================================

This module demonstrates various regression algorithms including:
- Linear Regression
- Polynomial Regression
- Ridge Regression
- Lasso Regression
- Elastic Net
- Random Forest Regressor

Author: RSK World
Website: https://rskworld.in
Email: help@rskworld.in
Phone: +91 93305 39277
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_regression, fetch_california_housing
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    explained_variance_score
)
import seaborn as sns

# Set style for better plots
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


def load_sample_data():
    """Load sample regression dataset"""
    try:
        # Try to load California housing dataset
        data = fetch_california_housing(as_frame=True)
        X = data.data
        y = data.target
        feature_names = data.feature_names
    except:
        # Fallback to synthetic data
        X, y = make_regression(
            n_samples=1000, n_features=8, n_informative=5,
            noise=10, random_state=42
        )
        X = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(X.shape[1])])
        y = pd.Series(y, name='target')
        feature_names = X.columns.tolist()
    
    return X, y, feature_names


def prepare_data(X, y, test_size=0.2, random_state=42):
    """Split and scale the data"""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler


def evaluate_regression(y_test, y_pred, model_name):
    """Evaluate regression model performance"""
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    evs = explained_variance_score(y_test, y_pred)
    
    print(f"\n{model_name} Metrics:")
    print(f"  Mean Squared Error (MSE): {mse:.4f}")
    print(f"  Root Mean Squared Error (RMSE): {rmse:.4f}")
    print(f"  Mean Absolute Error (MAE): {mae:.4f}")
    print(f"  R² Score: {r2:.4f}")
    print(f"  Explained Variance Score: {evs:.4f}")
    
    return {'MSE': mse, 'RMSE': rmse, 'MAE': mae, 'R2': r2, 'EVS': evs}


def train_linear_regression(X_train, X_test, y_train, y_test):
    """Train and evaluate Linear Regression"""
    print("\n" + "="*60)
    print("LINEAR REGRESSION")
    print("="*60)
    
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    
    metrics = evaluate_regression(y_test, y_pred, "Linear Regression")
    
    # Cross-validation
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='r2')
    print(f"\nCross-validation R² scores: {cv_scores}")
    print(f"Mean CV R² score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    return model, y_pred, metrics


def train_polynomial_regression(X_train, X_test, y_train, y_test, degree=2):
    """Train and evaluate Polynomial Regression"""
    print("\n" + "="*60)
    print(f"POLYNOMIAL REGRESSION (Degree {degree})")
    print("="*60)
    
    # Create polynomial features
    poly_features = PolynomialFeatures(degree=degree)
    X_train_poly = poly_features.fit_transform(X_train)
    X_test_poly = poly_features.transform(X_test)
    
    model = LinearRegression()
    model.fit(X_train_poly, y_train)
    
    y_pred = model.predict(X_test_poly)
    
    metrics = evaluate_regression(y_test, y_pred, "Polynomial Regression")
    
    cv_scores = cross_val_score(model, X_train_poly, y_train, cv=5, scoring='r2')
    print(f"\nCross-validation R² scores: {cv_scores}")
    print(f"Mean CV R² score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    return model, y_pred, metrics, poly_features


def train_ridge_regression(X_train, X_test, y_train, y_test, alpha=1.0):
    """Train and evaluate Ridge Regression"""
    print("\n" + "="*60)
    print(f"RIDGE REGRESSION (Alpha={alpha})")
    print("="*60)
    
    model = Ridge(alpha=alpha, random_state=42)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    
    metrics = evaluate_regression(y_test, y_pred, "Ridge Regression")
    
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='r2')
    print(f"\nCross-validation R² scores: {cv_scores}")
    print(f"Mean CV R² score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    return model, y_pred, metrics


def train_lasso_regression(X_train, X_test, y_train, y_test, alpha=1.0):
    """Train and evaluate Lasso Regression"""
    print("\n" + "="*60)
    print(f"LASSO REGRESSION (Alpha={alpha})")
    print("="*60)
    
    model = Lasso(alpha=alpha, random_state=42, max_iter=1000)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    
    metrics = evaluate_regression(y_test, y_pred, "Lasso Regression")
    
    # Feature selection (Lasso can zero out coefficients)
    n_features_selected = np.sum(np.abs(model.coef_) > 1e-5)
    print(f"\nFeatures selected: {n_features_selected} out of {len(model.coef_)}")
    
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='r2')
    print(f"Cross-validation R² scores: {cv_scores}")
    print(f"Mean CV R² score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    return model, y_pred, metrics


def train_elastic_net(X_train, X_test, y_train, y_test, alpha=1.0, l1_ratio=0.5):
    """Train and evaluate Elastic Net"""
    print("\n" + "="*60)
    print(f"ELASTIC NET (Alpha={alpha}, L1 Ratio={l1_ratio})")
    print("="*60)
    
    model = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, random_state=42, max_iter=1000)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    
    metrics = evaluate_regression(y_test, y_pred, "Elastic Net")
    
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='r2')
    print(f"\nCross-validation R² scores: {cv_scores}")
    print(f"Mean CV R² score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    return model, y_pred, metrics


def train_random_forest_regressor(X_train, X_test, y_train, y_test):
    """Train and evaluate Random Forest Regressor"""
    print("\n" + "="*60)
    print("RANDOM FOREST REGRESSOR")
    print("="*60)
    
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    
    metrics = evaluate_regression(y_test, y_pred, "Random Forest Regressor")
    
    # Feature importance
    feature_importance = pd.Series(
        model.feature_importances_,
        index=range(X_train.shape[1])
    ).sort_values(ascending=False)
    print(f"\nTop 5 Most Important Features:\n{feature_importance.head()}")
    
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='r2')
    print(f"\nCross-validation R² scores: {cv_scores}")
    print(f"Mean CV R² score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    return model, y_pred, metrics


def plot_predictions(y_test, y_pred, model_name, ax=None):
    """Plot actual vs predicted values"""
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))
    
    ax.scatter(y_test, y_pred, alpha=0.6, s=50)
    
    # Perfect prediction line
    min_val = min(min(y_test), min(y_pred))
    max_val = max(max(y_test), max(y_pred))
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')
    
    ax.set_xlabel('Actual Values')
    ax.set_ylabel('Predicted Values')
    ax.set_title(f'{model_name} - Actual vs Predicted')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    return ax


def plot_residuals(y_test, y_pred, model_name, ax=None):
    """Plot residuals"""
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))
    
    residuals = y_test - y_pred
    ax.scatter(y_pred, residuals, alpha=0.6, s=50)
    ax.axhline(y=0, color='r', linestyle='--', lw=2)
    
    ax.set_xlabel('Predicted Values')
    ax.set_ylabel('Residuals')
    ax.set_title(f'{model_name} - Residual Plot')
    ax.grid(True, alpha=0.3)
    
    return ax


def compare_models(models_results, y_test):
    """Compare model R² scores"""
    r2_scores = {name: metrics['R2'] for name, (_, _, metrics) in models_results.items()}
    
    plt.figure(figsize=(12, 6))
    models = list(r2_scores.keys())
    scores = list(r2_scores.values())
    
    bars = plt.bar(models, scores, color=sns.color_palette("husl", len(models)))
    plt.ylabel('R² Score')
    plt.title('Model Comparison - R² Scores')
    plt.xticks(rotation=45, ha='right')
    plt.ylim([0, 1])
    plt.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar, score in zip(bars, scores):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{score:.3f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.show()
    
    return r2_scores


def main():
    """Main function to run all regression examples"""
    print("="*60)
    print("REGRESSION MODELS WITH SCIKIT-LEARN")
    print("="*60)
    print("\nAuthor: RSK World")
    print("Website: https://rskworld.in")
    print("Email: help@rskworld.in")
    print("Phone: +91 93305 39277")
    print("="*60)
    
    # Load data
    print("\nLoading dataset...")
    X, y, feature_names = load_sample_data()
    print(f"Dataset shape: {X.shape}")
    print(f"Features: {feature_names}")
    print(f"Target statistics:\n{y.describe()}")
    
    # Prepare data
    X_train, X_test, y_train, y_test, scaler = prepare_data(X, y)
    
    # Train models
    models_results = {}
    
    # Linear Regression
    lr_model, lr_pred, lr_metrics = train_linear_regression(
        X_train, X_test, y_train, y_test
    )
    models_results['Linear Regression'] = (lr_model, lr_pred, lr_metrics)
    
    # Polynomial Regression
    poly_model, poly_pred, poly_metrics, poly_features = train_polynomial_regression(
        X_train, X_test, y_train, y_test, degree=2
    )
    models_results['Polynomial Regression'] = (poly_model, poly_pred, poly_metrics)
    
    # Ridge Regression
    ridge_model, ridge_pred, ridge_metrics = train_ridge_regression(
        X_train, X_test, y_train, y_test, alpha=1.0
    )
    models_results['Ridge Regression'] = (ridge_model, ridge_pred, ridge_metrics)
    
    # Lasso Regression
    lasso_model, lasso_pred, lasso_metrics = train_lasso_regression(
        X_train, X_test, y_train, y_test, alpha=0.1
    )
    models_results['Lasso Regression'] = (lasso_model, lasso_pred, lasso_metrics)
    
    # Elastic Net
    en_model, en_pred, en_metrics = train_elastic_net(
        X_train, X_test, y_train, y_test, alpha=0.1, l1_ratio=0.5
    )
    models_results['Elastic Net'] = (en_model, en_pred, en_metrics)
    
    # Random Forest Regressor
    rf_model, rf_pred, rf_metrics = train_random_forest_regressor(
        X_train, X_test, y_train, y_test
    )
    models_results['Random Forest'] = (rf_model, rf_pred, rf_metrics)
    
    # Visualizations
    print("\n" + "="*60)
    print("GENERATING VISUALIZATIONS")
    print("="*60)
    
    # Compare models
    r2_scores = compare_models(models_results, y_test)
    
    # Plot predictions for top 3 models
    top_models = sorted(r2_scores.items(), key=lambda x: x[1], reverse=True)[:3]
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    for idx, (model_name, _) in enumerate(top_models):
        _, y_pred, _ = models_results[model_name]
        plot_predictions(y_test, y_pred, model_name, ax=axes[idx*2])
        plot_residuals(y_test, y_pred, model_name, ax=axes[idx*2+1])
    
    plt.tight_layout()
    plt.show()
    
    print("\n" + "="*60)
    print("REGRESSION ANALYSIS COMPLETE")
    print("="*60)
    print("\nBest Model:", max(r2_scores, key=r2_scores.get))
    print("Best R² Score:", max(r2_scores.values()))


if __name__ == "__main__":
    main()

