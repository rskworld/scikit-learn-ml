"""
Dimensionality Reduction Techniques with Scikit-learn
======================================================

This module demonstrates various dimensionality reduction techniques:
- Principal Component Analysis (PCA)
- Linear Discriminant Analysis (LDA)
- t-SNE
- UMAP (if available)
- Independent Component Analysis (ICA)
- Factor Analysis

Author: RSK World
Website: https://rskworld.in
Email: help@rskworld.in
Phone: +91 93305 39277
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris, load_breast_cancer, make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA, FastICA, FactorAnalysis
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.manifold import TSNE
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier
import seaborn as sns

# Try to import UMAP
try:
    import umap
    UMAP_AVAILABLE = True
except ImportError:
    UMAP_AVAILABLE = False
    print("UMAP not available. Install with: pip install umap-learn")

# Set style for better plots
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


def load_data():
    """Load sample dataset"""
    data = load_iris()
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


def apply_pca(X_train, X_test, n_components=2):
    """Apply Principal Component Analysis"""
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
    
    return pca, X_train_pca, X_test_pca, explained_variance


def apply_lda(X_train, X_test, y_train, n_components=None):
    """Apply Linear Discriminant Analysis"""
    print("\n" + "="*60)
    print("LINEAR DISCRIMINANT ANALYSIS (LDA)")
    print("="*60)
    
    n_classes = len(np.unique(y_train))
    n_components = min(n_components or (n_classes - 1), X_train.shape[1])
    
    lda = LinearDiscriminantAnalysis(n_components=n_components)
    X_train_lda = lda.fit_transform(X_train, y_train)
    X_test_lda = lda.transform(X_test)
    
    explained_variance = lda.explained_variance_ratio_
    print(f"\nExplained variance ratio: {explained_variance}")
    print(f"Total variance explained: {np.sum(explained_variance):.4f}")
    
    return lda, X_train_lda, X_test_lda, explained_variance


def apply_tsne(X_train, X_test, n_components=2, perplexity=30):
    """Apply t-SNE"""
    print("\n" + "="*60)
    print(f"t-DISTRIBUTED STOCHASTIC NEIGHBOR EMBEDDING (t-SNE) - {n_components} components")
    print("="*60)
    print("Note: t-SNE is computationally expensive and non-deterministic")
    
    # Combine train and test for t-SNE (it works better on full dataset)
    X_combined = np.vstack([X_train, X_test])
    tsne = TSNE(n_components=n_components, perplexity=perplexity, random_state=42)
    X_tsne = tsne.fit_transform(X_combined)
    
    # Split back
    X_train_tsne = X_tsne[:len(X_train)]
    X_test_tsne = X_tsne[len(X_train):]
    
    print(f"\nt-SNE transformation completed")
    print(f"Shape: {X_train_tsne.shape}")
    
    return tsne, X_train_tsne, X_test_tsne


def apply_umap(X_train, X_test, n_components=2, n_neighbors=15):
    """Apply UMAP"""
    if not UMAP_AVAILABLE:
        print("\nUMAP is not available. Skipping...")
        return None, None, None
    
    print("\n" + "="*60)
    print(f"UMAP - {n_components} components")
    print("="*60)
    
    # Combine train and test for UMAP
    X_combined = np.vstack([X_train, X_test])
    reducer = umap.UMAP(n_components=n_components, n_neighbors=n_neighbors, random_state=42)
    X_umap = reducer.fit_transform(X_combined)
    
    # Split back
    X_train_umap = X_umap[:len(X_train)]
    X_test_umap = X_umap[len(X_train):]
    
    print(f"\nUMAP transformation completed")
    print(f"Shape: {X_train_umap.shape}")
    
    return reducer, X_train_umap, X_test_umap


def apply_ica(X_train, X_test, n_components=2):
    """Apply Independent Component Analysis"""
    print("\n" + "="*60)
    print(f"INDEPENDENT COMPONENT ANALYSIS (ICA) - {n_components} components")
    print("="*60)
    
    ica = FastICA(n_components=n_components, random_state=42, max_iter=1000)
    X_train_ica = ica.fit_transform(X_train)
    X_test_ica = ica.transform(X_test)
    
    print(f"\nICA transformation completed")
    print(f"Shape: {X_train_ica.shape}")
    
    return ica, X_train_ica, X_test_ica


def apply_factor_analysis(X_train, X_test, n_components=2):
    """Apply Factor Analysis"""
    print("\n" + "="*60)
    print(f"FACTOR ANALYSIS - {n_components} components")
    print("="*60)
    
    fa = FactorAnalysis(n_components=n_components, random_state=42, max_iter=1000)
    X_train_fa = fa.fit_transform(X_train)
    X_test_fa = fa.transform(X_test)
    
    print(f"\nFactor Analysis transformation completed")
    print(f"Shape: {X_train_fa.shape}")
    
    return fa, X_train_fa, X_test_fa


def plot_2d_visualization(X_reduced, y, title, method_name):
    """Plot 2D visualization of reduced data"""
    plt.figure(figsize=(10, 8))
    
    if X_reduced.shape[1] >= 2:
        scatter = plt.scatter(X_reduced[:, 0], X_reduced[:, 1], c=y, 
                            cmap='viridis', s=50, alpha=0.6, edgecolors='k', linewidth=0.5)
        plt.xlabel(f'{method_name} Component 1')
        plt.ylabel(f'{method_name} Component 2')
        plt.title(title)
        plt.colorbar(scatter, label='Class')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
    else:
        print(f"Cannot plot 2D visualization for {method_name} (only {X_reduced.shape[1]} component)")


def evaluate_classification(X_train, X_test, y_train, y_test, method_name):
    """Evaluate classification performance on reduced data"""
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\n{method_name} - Classification Accuracy: {accuracy:.4f}")
    return accuracy


def plot_variance_explained(pca_variance, lda_variance=None):
    """Plot explained variance for PCA and LDA"""
    fig, axes = plt.subplots(1, 2 if lda_variance is not None else 1, figsize=(14, 5))
    if lda_variance is None:
        axes = [axes]
    
    # PCA variance
    axes[0].bar(range(1, len(pca_variance) + 1), pca_variance, alpha=0.7)
    axes[0].plot(range(1, len(pca_variance) + 1), np.cumsum(pca_variance), 'ro-')
    axes[0].set_xlabel('Principal Component')
    axes[0].set_ylabel('Explained Variance Ratio')
    axes[0].set_title('PCA - Explained Variance')
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(['Cumulative', 'Individual'])
    
    # LDA variance
    if lda_variance is not None:
        axes[1].bar(range(1, len(lda_variance) + 1), lda_variance, alpha=0.7)
        axes[1].plot(range(1, len(lda_variance) + 1), np.cumsum(lda_variance), 'ro-')
        axes[1].set_xlabel('Linear Discriminant')
        axes[1].set_ylabel('Explained Variance Ratio')
        axes[1].set_title('LDA - Explained Variance')
        axes[1].grid(True, alpha=0.3)
        axes[1].legend(['Cumulative', 'Individual'])
    
    plt.tight_layout()
    plt.show()


def main():
    """Main function to run all dimensionality reduction examples"""
    print("="*60)
    print("DIMENSIONALITY REDUCTION WITH SCIKIT-LEARN")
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
    
    # Apply dimensionality reduction techniques
    results = {}
    accuracies = {}
    
    # PCA
    pca, X_train_pca, X_test_pca, pca_variance = apply_pca(X_train, X_test, n_components=2)
    results['PCA'] = (X_train_pca, X_test_pca)
    plot_2d_visualization(X_train_pca, y_train, 'PCA - 2D Visualization', 'PCA')
    accuracies['PCA'] = evaluate_classification(X_train_pca, X_test_pca, y_train, y_test, 'PCA')
    
    # LDA
    lda, X_train_lda, X_test_lda, lda_variance = apply_lda(X_train, X_test, y_train, n_components=2)
    results['LDA'] = (X_train_lda, X_test_lda)
    plot_2d_visualization(X_train_lda, y_train, 'LDA - 2D Visualization', 'LDA')
    accuracies['LDA'] = evaluate_classification(X_train_lda, X_test_lda, y_train, y_test, 'LDA')
    
    # Plot variance explained
    plot_variance_explained(pca_variance, lda_variance)
    
    # t-SNE
    tsne, X_train_tsne, X_test_tsne = apply_tsne(X_train, X_test, n_components=2)
    if tsne is not None:
        results['t-SNE'] = (X_train_tsne, X_test_tsne)
        plot_2d_visualization(X_train_tsne, y_train, 't-SNE - 2D Visualization', 't-SNE')
        accuracies['t-SNE'] = evaluate_classification(X_train_tsne, X_test_tsne, y_train, y_test, 't-SNE')
    
    # UMAP
    umap_reducer, X_train_umap, X_test_umap = apply_umap(X_train, X_test, n_components=2)
    if umap_reducer is not None:
        results['UMAP'] = (X_train_umap, X_test_umap)
        plot_2d_visualization(X_train_umap, y_train, 'UMAP - 2D Visualization', 'UMAP')
        accuracies['UMAP'] = evaluate_classification(X_train_umap, X_test_umap, y_train, y_test, 'UMAP')
    
    # ICA
    ica, X_train_ica, X_test_ica = apply_ica(X_train, X_test, n_components=2)
    results['ICA'] = (X_train_ica, X_test_ica)
    plot_2d_visualization(X_train_ica, y_train, 'ICA - 2D Visualization', 'ICA')
    accuracies['ICA'] = evaluate_classification(X_train_ica, X_test_ica, y_train, y_test, 'ICA')
    
    # Factor Analysis
    fa, X_train_fa, X_test_fa = apply_factor_analysis(X_train, X_test, n_components=2)
    results['Factor Analysis'] = (X_train_fa, X_test_fa)
    plot_2d_visualization(X_train_fa, y_train, 'Factor Analysis - 2D Visualization', 'Factor Analysis')
    accuracies['Factor Analysis'] = evaluate_classification(X_train_fa, X_test_fa, y_train, y_test, 'Factor Analysis')
    
    # Compare methods
    print("\n" + "="*60)
    print("DIMENSIONALITY REDUCTION METHODS COMPARISON")
    print("="*60)
    
    comparison_df = pd.DataFrame({
        'Method': list(accuracies.keys()),
        'Accuracy': list(accuracies.values())
    }).sort_values('Accuracy', ascending=False)
    
    print("\n" + comparison_df.to_string(index=False))
    
    # Plot comparison
    plt.figure(figsize=(10, 6))
    methods = comparison_df['Method']
    scores = comparison_df['Accuracy']
    bars = plt.bar(methods, scores, color=sns.color_palette("husl", len(methods)))
    plt.ylabel('Classification Accuracy')
    plt.title('Dimensionality Reduction Methods - Classification Accuracy')
    plt.xticks(rotation=45, ha='right')
    plt.ylim([0, 1])
    plt.grid(True, alpha=0.3, axis='y')
    
    for bar, score in zip(bars, scores):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{score:.3f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.show()
    
    print("\n" + "="*60)
    print("DIMENSIONALITY REDUCTION ANALYSIS COMPLETE")
    print("="*60)


if __name__ == "__main__":
    main()

