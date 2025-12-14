"""
Feature Engineering and Preprocessing with Scikit-learn
========================================================

This module demonstrates various preprocessing and feature engineering techniques:
- Data Scaling (StandardScaler, MinMaxScaler, RobustScaler)
- Encoding Categorical Variables (LabelEncoder, OneHotEncoder)
- Handling Missing Values
- Feature Selection
- Feature Transformation (PCA, Feature Selection)
- Pipeline Creation

Author: RSK World
Website: https://rskworld.in
Email: help@rskworld.in
Phone: +91 93305 39277
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris, make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import (
    StandardScaler, MinMaxScaler, RobustScaler, Normalizer,
    LabelEncoder, OneHotEncoder, OrdinalEncoder,
    PolynomialFeatures, PowerTransformer, QuantileTransformer
)
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.feature_selection import (
    SelectKBest, f_classif, chi2, mutual_info_classif,
    RFE, SelectFromModel, VarianceThreshold
)
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score
import seaborn as sns

# Set style for better plots
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


def create_sample_data():
    """Create sample dataset with mixed data types"""
    # Create numerical features
    X_num, y = make_classification(
        n_samples=1000, n_features=10, n_informative=5,
        n_redundant=2, n_clusters_per_class=1, random_state=42
    )
    
    # Create DataFrame
    df = pd.DataFrame(X_num, columns=[f'feature_{i}' for i in range(X_num.shape[1])])
    df['target'] = y
    
    # Add some categorical features
    df['category_A'] = np.random.choice(['A', 'B', 'C'], size=len(df))
    df['category_B'] = np.random.choice(['X', 'Y', 'Z'], size=len(df))
    
    # Add some missing values
    np.random.seed(42)
    missing_indices = np.random.choice(df.index, size=int(len(df) * 0.05), replace=False)
    df.loc[missing_indices, 'feature_0'] = np.nan
    
    return df


def demonstrate_scaling(X_train, X_test):
    """Demonstrate different scaling techniques"""
    print("\n" + "="*60)
    print("DATA SCALING TECHNIQUES")
    print("="*60)
    
    scalers = {
        'Original': (None, X_train, X_test),
        'StandardScaler': (StandardScaler(), None, None),
        'MinMaxScaler': (MinMaxScaler(), None, None),
        'RobustScaler': (RobustScaler(), None, None),
        'Normalizer': (Normalizer(), None, None)
    }
    
    results = {}
    
    for name, (scaler, X_train_scaled, X_test_scaled) in scalers.items():
        if scaler is None:
            X_train_scaled, X_test_scaled = X_train, X_test
        else:
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
        
        # Calculate statistics
        mean = np.mean(X_train_scaled, axis=0)
        std = np.std(X_train_scaled, axis=0)
        min_val = np.min(X_train_scaled, axis=0)
        max_val = np.max(X_train_scaled, axis=0)
        
        print(f"\n{name}:")
        print(f"  Mean: {mean[:3]}... (showing first 3 features)")
        print(f"  Std:  {std[:3]}...")
        print(f"  Min:  {min_val[:3]}...")
        print(f"  Max:  {max_val[:3]}...")
        
        results[name] = (X_train_scaled, X_test_scaled, scaler)
    
    return results


def plot_scaling_comparison(scaling_results):
    """Plot comparison of different scaling techniques"""
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    for idx, (name, (X_scaled, _, _)) in enumerate(scaling_results.items()):
        if name == 'Original':
            continue
        
        ax = axes[idx - 1] if idx > 0 else axes[0]
        ax.hist(X_scaled[:, 0], bins=30, alpha=0.7, edgecolor='black')
        ax.set_title(f'{name} - Feature 0 Distribution')
        ax.set_xlabel('Value')
        ax.set_ylabel('Frequency')
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


def demonstrate_encoding(df):
    """Demonstrate different encoding techniques"""
    print("\n" + "="*60)
    print("CATEGORICAL ENCODING TECHNIQUES")
    print("="*60)
    
    # Label Encoding
    print("\nLabel Encoding:")
    label_encoder = LabelEncoder()
    df_labeled = df.copy()
    df_labeled['category_A_encoded'] = label_encoder.fit_transform(df['category_A'])
    print(f"Original: {df['category_A'].unique()}")
    print(f"Encoded:  {df_labeled['category_A_encoded'].unique()}")
    
    # One-Hot Encoding
    print("\nOne-Hot Encoding:")
    onehot_encoder = OneHotEncoder(sparse_output=False, drop='first')
    category_A_encoded = onehot_encoder.fit_transform(df[['category_A']])
    print(f"Shape: {category_A_encoded.shape}")
    print(f"Categories: {onehot_encoder.categories_}")
    
    # Ordinal Encoding
    print("\nOrdinal Encoding:")
    ordinal_encoder = OrdinalEncoder()
    category_encoded = ordinal_encoder.fit_transform(df[['category_A', 'category_B']])
    print(f"Shape: {category_encoded.shape}")
    print(f"Categories: {ordinal_encoder.categories_}")
    
    return {
        'label_encoder': label_encoder,
        'onehot_encoder': onehot_encoder,
        'ordinal_encoder': ordinal_encoder
    }


def demonstrate_missing_values(df):
    """Demonstrate handling missing values"""
    print("\n" + "="*60)
    print("HANDLING MISSING VALUES")
    print("="*60)
    
    # Check missing values
    missing_count = df.isnull().sum()
    print(f"\nMissing values per column:\n{missing_count[missing_count > 0]}")
    
    # Simple Imputer - Mean
    print("\nSimple Imputer (Mean):")
    imputer_mean = SimpleImputer(strategy='mean')
    X_imputed_mean = imputer_mean.fit_transform(df[['feature_0']])
    print(f"Original mean: {df['feature_0'].mean():.4f}")
    print(f"Imputed mean: {np.mean(X_imputed_mean):.4f}")
    
    # Simple Imputer - Median
    print("\nSimple Imputer (Median):")
    imputer_median = SimpleImputer(strategy='median')
    X_imputed_median = imputer_median.fit_transform(df[['feature_0']])
    print(f"Original median: {df['feature_0'].median():.4f}")
    print(f"Imputed median: {np.median(X_imputed_median):.4f}")
    
    # KNN Imputer
    print("\nKNN Imputer:")
    knn_imputer = KNNImputer(n_neighbors=5)
    X_imputed_knn = knn_imputer.fit_transform(df[['feature_0', 'feature_1']])
    print(f"Shape after imputation: {X_imputed_knn.shape}")
    
    return {
        'imputer_mean': imputer_mean,
        'imputer_median': imputer_median,
        'knn_imputer': knn_imputer
    }


def demonstrate_feature_selection(X, y):
    """Demonstrate feature selection techniques"""
    print("\n" + "="*60)
    print("FEATURE SELECTION TECHNIQUES")
    print("="*60)
    
    # Variance Threshold
    print("\nVariance Threshold:")
    variance_selector = VarianceThreshold(threshold=0.01)
    X_variance = variance_selector.fit_transform(X)
    print(f"Original features: {X.shape[1]}")
    print(f"Features after variance threshold: {X_variance.shape[1]}")
    
    # SelectKBest
    print("\nSelectKBest (f_classif):")
    kbest_selector = SelectKBest(score_func=f_classif, k=5)
    X_kbest = kbest_selector.fit_transform(X, y)
    selected_features = kbest_selector.get_support(indices=True)
    print(f"Selected {len(selected_features)} features: {selected_features}")
    print(f"Feature scores: {kbest_selector.scores_[selected_features]}")
    
    # RFE (Recursive Feature Elimination)
    print("\nRFE (Recursive Feature Elimination):")
    rfe_selector = RFE(
        estimator=LogisticRegression(random_state=42, max_iter=1000),
        n_features_to_select=5
    )
    X_rfe = rfe_selector.fit_transform(X, y)
    rfe_features = rfe_selector.get_support(indices=True)
    print(f"Selected {len(rfe_features)} features: {rfe_features}")
    
    # SelectFromModel
    print("\nSelectFromModel (Random Forest):")
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X, y)
    model_selector = SelectFromModel(rf_model, prefit=True, max_features=5)
    X_model = model_selector.transform(X)
    model_features = model_selector.get_support(indices=True)
    print(f"Selected {len(model_features)} features: {model_features}")
    
    return {
        'variance_selector': variance_selector,
        'kbest_selector': kbest_selector,
        'rfe_selector': rfe_selector,
        'model_selector': model_selector
    }


def demonstrate_pca(X_train, X_test, n_components=2):
    """Demonstrate Principal Component Analysis"""
    print("\n" + "="*60)
    print(f"PRINCIPAL COMPONENT ANALYSIS (PCA) - {n_components} components")
    print("="*60)
    
    pca = PCA(n_components=n_components)
    X_train_pca = pca.fit_transform(X_train)
    X_test_pca = pca.transform(X_test)
    
    explained_variance = pca.explained_variance_ratio_
    cumulative_variance = np.cumsum(explained_variance)
    
    print(f"\nExplained variance ratio: {explained_variance}")
    print(f"Cumulative explained variance: {cumulative_variance}")
    print(f"Total variance explained: {cumulative_variance[-1]:.4f}")
    
    # Plot explained variance
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.bar(range(1, len(explained_variance) + 1), explained_variance, alpha=0.7)
    plt.xlabel('Principal Component')
    plt.ylabel('Explained Variance Ratio')
    plt.title('Explained Variance by Component')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.plot(range(1, len(cumulative_variance) + 1), cumulative_variance, 'o-')
    plt.xlabel('Number of Components')
    plt.ylabel('Cumulative Explained Variance')
    plt.title('Cumulative Explained Variance')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    return pca, X_train_pca, X_test_pca


def demonstrate_pipeline(X_train, X_test, y_train, y_test):
    """Demonstrate creating preprocessing pipelines"""
    print("\n" + "="*60)
    print("PREPROCESSING PIPELINES")
    print("="*60)
    
    # Simple pipeline
    simple_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', LogisticRegression(random_state=42, max_iter=1000))
    ])
    
    simple_pipeline.fit(X_train, y_train)
    simple_pred = simple_pipeline.predict(X_test)
    simple_accuracy = accuracy_score(y_test, simple_pred)
    print(f"\nSimple Pipeline Accuracy: {simple_accuracy:.4f}")
    
    # Pipeline with feature selection
    selection_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('feature_selection', SelectKBest(score_func=f_classif, k=5)),
        ('classifier', LogisticRegression(random_state=42, max_iter=1000))
    ])
    
    selection_pipeline.fit(X_train, y_train)
    selection_pred = selection_pipeline.predict(X_test)
    selection_accuracy = accuracy_score(y_test, selection_pred)
    print(f"Pipeline with Feature Selection Accuracy: {selection_accuracy:.4f}")
    
    # Pipeline with PCA
    pca_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('pca', PCA(n_components=5)),
        ('classifier', LogisticRegression(random_state=42, max_iter=1000))
    ])
    
    pca_pipeline.fit(X_train, y_train)
    pca_pred = pca_pipeline.predict(X_test)
    pca_accuracy = accuracy_score(y_test, pca_pred)
    print(f"Pipeline with PCA Accuracy: {pca_accuracy:.4f}")
    
    return {
        'simple': simple_pipeline,
        'selection': selection_pipeline,
        'pca': pca_pipeline
    }


def main():
    """Main function to run all preprocessing examples"""
    print("="*60)
    print("FEATURE ENGINEERING AND PREPROCESSING WITH SCIKIT-LEARN")
    print("="*60)
    print("\nAuthor: RSK World")
    print("Website: https://rskworld.in")
    print("Email: help@rskworld.in")
    print("Phone: +91 93305 39277")
    print("="*60)
    
    # Create sample data
    print("\nCreating sample dataset...")
    df = create_sample_data()
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    
    # Prepare data for ML
    X = df.drop(['target', 'category_A', 'category_B'], axis=1)
    y = df['target']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Scaling
    scaling_results = demonstrate_scaling(X_train.values, X_test.values)
    plot_scaling_comparison(scaling_results)
    
    # Encoding
    encoding_results = demonstrate_encoding(df)
    
    # Missing values
    missing_results = demonstrate_missing_values(df)
    
    # Feature selection
    feature_selection_results = demonstrate_feature_selection(X_train.values, y_train.values)
    
    # PCA
    pca, X_train_pca, X_test_pca = demonstrate_pca(X_train.values, X_test.values, n_components=5)
    
    # Pipelines
    pipeline_results = demonstrate_pipeline(
        X_train.values, X_test.values, y_train.values, y_test.values
    )
    
    print("\n" + "="*60)
    print("PREPROCESSING ANALYSIS COMPLETE")
    print("="*60)


if __name__ == "__main__":
    main()

