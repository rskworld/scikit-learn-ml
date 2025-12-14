"""
Clustering Techniques with Scikit-learn
========================================

This module demonstrates various clustering algorithms including:
- K-Means Clustering
- DBSCAN
- Hierarchical Clustering (Agglomerative)
- Mean Shift
- Spectral Clustering

Author: RSK World
Website: https://rskworld.in
Email: help@rskworld.in
Phone: +91 93305 39277
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs, make_moons, make_circles, load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import (
    KMeans, DBSCAN, AgglomerativeClustering,
    MeanShift, SpectralClustering
)
from sklearn.metrics import (
    silhouette_score, adjusted_rand_score,
    homogeneity_score, completeness_score, v_measure_score
)
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram, linkage

# Set style for better plots
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


def generate_sample_datasets():
    """Generate various sample datasets for clustering"""
    datasets = {}
    
    # Blob dataset
    X_blob, y_blob = make_blobs(
        n_samples=300, centers=4, n_features=2,
        random_state=42, cluster_std=0.60
    )
    datasets['Blobs'] = (X_blob, y_blob)
    
    # Moons dataset
    X_moons, y_moons = make_moons(n_samples=300, noise=0.05, random_state=42)
    datasets['Moons'] = (X_moons, y_moons)
    
    # Circles dataset
    X_circles, y_circles = make_circles(
        n_samples=300, noise=0.05, factor=0.5, random_state=42
    )
    datasets['Circles'] = (X_circles, y_circles)
    
    # Iris dataset
    iris = load_iris()
    X_iris = iris.data[:, :2]  # Use first 2 features for visualization
    y_iris = iris.target
    datasets['Iris'] = (X_iris, y_iris)
    
    return datasets


def scale_data(X):
    """Scale the data"""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, scaler


def kmeans_clustering(X, n_clusters=3, random_state=42):
    """Perform K-Means clustering"""
    print("\n" + "="*60)
    print(f"K-MEANS CLUSTERING (n_clusters={n_clusters})")
    print("="*60)
    
    model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    labels = model.fit_predict(X)
    
    # Evaluation metrics
    silhouette = silhouette_score(X, labels)
    print(f"Silhouette Score: {silhouette:.4f}")
    print(f"Inertia (Within-cluster sum of squares): {model.inertia_:.4f}")
    print(f"Number of iterations: {model.n_iter_}")
    
    return model, labels, {'silhouette': silhouette, 'inertia': model.inertia_}


def dbscan_clustering(X, eps=0.5, min_samples=5):
    """Perform DBSCAN clustering"""
    print("\n" + "="*60)
    print(f"DBSCAN CLUSTERING (eps={eps}, min_samples={min_samples})")
    print("="*60)
    
    model = DBSCAN(eps=eps, min_samples=min_samples)
    labels = model.fit_predict(X)
    
    # Count clusters (excluding noise points labeled as -1)
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = list(labels).count(-1)
    
    print(f"Number of clusters found: {n_clusters}")
    print(f"Number of noise points: {n_noise}")
    
    if n_clusters > 1:
        # Silhouette score (only if more than 1 cluster and not all noise)
        non_noise_mask = labels != -1
        if np.sum(non_noise_mask) > 1 and len(set(labels[non_noise_mask])) > 1:
            silhouette = silhouette_score(X[non_noise_mask], labels[non_noise_mask])
            print(f"Silhouette Score (excluding noise): {silhouette:.4f}")
        else:
            silhouette = -1
    else:
        silhouette = -1
    
    return model, labels, {
        'n_clusters': n_clusters,
        'n_noise': n_noise,
        'silhouette': silhouette
    }


def hierarchical_clustering(X, n_clusters=3, linkage_method='ward'):
    """Perform Hierarchical (Agglomerative) Clustering"""
    print("\n" + "="*60)
    print(f"HIERARCHICAL CLUSTERING (n_clusters={n_clusters}, linkage={linkage_method})")
    print("="*60)
    
    model = AgglomerativeClustering(
        n_clusters=n_clusters, linkage=linkage_method
    )
    labels = model.fit_predict(X)
    
    # Evaluation metrics
    silhouette = silhouette_score(X, labels)
    print(f"Silhouette Score: {silhouette:.4f}")
    
    return model, labels, {'silhouette': silhouette}


def mean_shift_clustering(X, bandwidth=None):
    """Perform Mean Shift clustering"""
    print("\n" + "="*60)
    print(f"MEAN SHIFT CLUSTERING")
    print("="*60)
    
    model = MeanShift(bandwidth=bandwidth)
    labels = model.fit_predict(X)
    
    n_clusters = len(set(labels))
    print(f"Number of clusters found: {n_clusters}")
    
    if n_clusters > 1:
        silhouette = silhouette_score(X, labels)
        print(f"Silhouette Score: {silhouette:.4f}")
    else:
        silhouette = -1
    
    return model, labels, {'n_clusters': n_clusters, 'silhouette': silhouette}


def spectral_clustering(X, n_clusters=3, random_state=42):
    """Perform Spectral Clustering"""
    print("\n" + "="*60)
    print(f"SPECTRAL CLUSTERING (n_clusters={n_clusters})")
    print("="*60)
    
    model = SpectralClustering(
        n_clusters=n_clusters, random_state=random_state, affinity='rbf'
    )
    labels = model.fit_predict(X)
    
    # Evaluation metrics
    silhouette = silhouette_score(X, labels)
    print(f"Silhouette Score: {silhouette:.4f}")
    
    return model, labels, {'silhouette': silhouette}


def plot_clusters(X, labels, title, ax=None, true_labels=None):
    """Plot clustering results"""
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))
    
    # Create scatter plot
    scatter = ax.scatter(X[:, 0], X[:, 1], c=labels, cmap='viridis', 
                        s=50, alpha=0.6, edgecolors='k', linewidth=0.5)
    
    # If true labels provided, mark them
    if true_labels is not None:
        # Mark true cluster centers or boundaries if needed
        pass
    
    ax.set_title(title)
    ax.set_xlabel('Feature 1')
    ax.set_ylabel('Feature 2')
    plt.colorbar(scatter, ax=ax, label='Cluster')
    ax.grid(True, alpha=0.3)
    
    return ax


def plot_dendrogram(X, method='ward', ax=None):
    """Plot dendrogram for hierarchical clustering"""
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 6))
    
    # Compute linkage matrix
    linkage_matrix = linkage(X, method=method)
    
    # Plot dendrogram
    dendrogram(linkage_matrix, ax=ax, leaf_rotation=90, leaf_font_size=8)
    ax.set_title(f'Dendrogram ({method} linkage)')
    ax.set_xlabel('Sample Index')
    ax.set_ylabel('Distance')
    ax.grid(True, alpha=0.3)
    
    return ax


def evaluate_clustering(X, labels, true_labels=None):
    """Evaluate clustering performance"""
    metrics = {}
    
    # Silhouette score
    if len(set(labels)) > 1:
        metrics['silhouette'] = silhouette_score(X, labels)
    
    # If true labels available, compute external metrics
    if true_labels is not None:
        metrics['adjusted_rand'] = adjusted_rand_score(true_labels, labels)
        metrics['homogeneity'] = homogeneity_score(true_labels, labels)
        metrics['completeness'] = completeness_score(true_labels, labels)
        metrics['v_measure'] = v_measure_score(true_labels, labels)
    
    return metrics


def find_optimal_k(X, max_k=10):
    """Find optimal number of clusters using elbow method and silhouette score"""
    inertias = []
    silhouette_scores = []
    k_range = range(2, max_k + 1)
    
    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X)
        inertias.append(kmeans.inertia_)
        silhouette_scores.append(silhouette_score(X, labels))
    
    # Plot elbow curve and silhouette scores
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Elbow curve
    ax1.plot(k_range, inertias, 'bo-', linewidth=2, markersize=8)
    ax1.set_xlabel('Number of Clusters (k)')
    ax1.set_ylabel('Inertia')
    ax1.set_title('Elbow Method')
    ax1.grid(True, alpha=0.3)
    
    # Silhouette scores
    ax2.plot(k_range, silhouette_scores, 'ro-', linewidth=2, markersize=8)
    ax2.set_xlabel('Number of Clusters (k)')
    ax2.set_ylabel('Silhouette Score')
    ax2.set_title('Silhouette Score vs Number of Clusters')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # Find optimal k (highest silhouette score)
    optimal_k = k_range[np.argmax(silhouette_scores)]
    print(f"\nOptimal number of clusters (based on silhouette score): {optimal_k}")
    
    return optimal_k, inertias, silhouette_scores


def main():
    """Main function to run all clustering examples"""
    print("="*60)
    print("CLUSTERING TECHNIQUES WITH SCIKIT-LEARN")
    print("="*60)
    print("\nAuthor: RSK World")
    print("Website: https://rskworld.in")
    print("Email: help@rskworld.in")
    print("Phone: +91 93305 39277")
    print("="*60)
    
    # Generate sample datasets
    print("\nGenerating sample datasets...")
    datasets = generate_sample_datasets()
    
    # Focus on Blobs dataset for main demonstration
    dataset_name = 'Blobs'
    X, y_true = datasets[dataset_name]
    X_scaled, scaler = scale_data(X)
    
    print(f"\nUsing {dataset_name} dataset")
    print(f"Dataset shape: {X.shape}")
    print(f"True number of clusters: {len(set(y_true))}")
    
    # Find optimal k
    print("\n" + "="*60)
    print("FINDING OPTIMAL NUMBER OF CLUSTERS")
    print("="*60)
    optimal_k, inertias, silhouette_scores = find_optimal_k(X_scaled, max_k=8)
    
    # Apply different clustering algorithms
    results = {}
    
    # K-Means
    kmeans_model, kmeans_labels, kmeans_metrics = kmeans_clustering(
        X_scaled, n_clusters=optimal_k
    )
    results['K-Means'] = (kmeans_model, kmeans_labels, kmeans_metrics)
    
    # DBSCAN
    dbscan_model, dbscan_labels, dbscan_metrics = dbscan_clustering(
        X_scaled, eps=0.5, min_samples=5
    )
    results['DBSCAN'] = (dbscan_model, dbscan_labels, dbscan_metrics)
    
    # Hierarchical Clustering
    hier_model, hier_labels, hier_metrics = hierarchical_clustering(
        X_scaled, n_clusters=optimal_k, linkage_method='ward'
    )
    results['Hierarchical'] = (hier_model, hier_labels, hier_metrics)
    
    # Mean Shift
    meanshift_model, meanshift_labels, meanshift_metrics = mean_shift_clustering(
        X_scaled
    )
    results['Mean Shift'] = (meanshift_model, meanshift_labels, meanshift_metrics)
    
    # Spectral Clustering
    spectral_model, spectral_labels, spectral_metrics = spectral_clustering(
        X_scaled, n_clusters=optimal_k
    )
    results['Spectral'] = (spectral_model, spectral_labels, spectral_metrics)
    
    # Visualizations
    print("\n" + "="*60)
    print("GENERATING VISUALIZATIONS")
    print("="*60)
    
    # Plot all clustering results
    n_models = len(results)
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    # Plot true labels
    plot_clusters(X, y_true, 'True Clusters', ax=axes[0])
    
    # Plot each clustering result
    for idx, (name, (_, labels, _)) in enumerate(results.items(), 1):
        plot_clusters(X, labels, name, ax=axes[idx], true_labels=y_true)
    
    # Hide unused subplot
    axes[-1].axis('off')
    
    plt.tight_layout()
    plt.show()
    
    # Plot dendrogram
    fig, ax = plt.subplots(figsize=(12, 6))
    plot_dendrogram(X_scaled, method='ward', ax=ax)
    plt.show()
    
    # Compare algorithms
    print("\n" + "="*60)
    print("CLUSTERING ALGORITHM COMPARISON")
    print("="*60)
    
    comparison_data = []
    for name, (_, labels, metrics) in results.items():
        eval_metrics = evaluate_clustering(X_scaled, labels, y_true)
        row = {'Algorithm': name}
        row.update(metrics)
        row.update(eval_metrics)
        comparison_data.append(row)
    
    comparison_df = pd.DataFrame(comparison_data)
    print("\n" + comparison_df.to_string(index=False))
    
    print("\n" + "="*60)
    print("CLUSTERING ANALYSIS COMPLETE")
    print("="*60)


if __name__ == "__main__":
    main()

