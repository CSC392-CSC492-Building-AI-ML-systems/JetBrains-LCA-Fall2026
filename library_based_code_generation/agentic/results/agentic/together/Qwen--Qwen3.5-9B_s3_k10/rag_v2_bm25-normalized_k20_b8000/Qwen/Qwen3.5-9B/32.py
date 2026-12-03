import numpy as np
import matplotlib.pyplot as plt
import time
import warnings
from sklearn.datasets import make_blobs
from sklearn.cluster import (
    MeanShift, MiniBatchKMeans, AgglomerativeClustering, SpectralClustering,
    DBSCAN, HDBSCAN, OPTICS, AffinityPropagation, Birch
)
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler
import hdbscan

# Suppress specific warnings related to kneighbors_graph
warnings.filterwarnings("ignore", message=".*kneighbors_graph.*")

# Helper function to generate toy datasets
def generate_toy_datasets():
    datasets = {}
    
    # 1. Noisy Circles
    X_circles, _ = make_blobs(n_samples=300, centers=3, n_features=2, cluster_std=0.8, random_state=42)
    X_circles = np.concatenate([X_circles, X_circles + np.random.normal(0, 0.5, X_circles.shape)] * 2)
    datasets['noisy_circles'] = X_circles
    
    # 2. Noisy Moons
    X_moons, _ = make_moons(n_samples=300, noise=0.25, random_state=42)
    datasets['noisy_moons'] = X_moons
    
    # 3. Blobs
    X_blobs, _ = make_blobs(n_samples=300, centers=4, n_features=2, cluster_std=0.6, random_state=42)
    datasets['blobs'] = X_blobs
    
    # 4. Anisotropically distributed data
    X_aniso = np.random.randn(300, 2)
    X_aniso[:, 0] *= 3
    X_aniso[:, 1] *= 0.5
    datasets['anisotropic'] = X_aniso
    
    # 5. Blobs with varied variances
    X_varied = np.vstack([
        np.random.randn(100, 2) * 0.5 + np.array([0, 0]),
        np.random.randn(100, 2) * 2.0 + np.array([3, 3]),
        np.random.randn(100, 2) * 1.0 + np.array([0, 3]),
        np.random.randn(100, 2) * 0.8 + np.array([3, 0])
    ])
    datasets['varied_variance'] = X_varied
    
    # 6. No structure
    X_no_structure = np.random.randn(300, 2)
    datasets['no_structure'] = X_no_structure
    
    return datasets

# Define clustering algorithms
def get_algorithms():
    algorithms = {
        'MeanShift': MeanShift(),
        'MiniBatchKMeans': MiniBatchKMeans(n_clusters=4, random_state=42),
        'AgglomerativeClustering': AgglomerativeClustering(n_clusters=4),
        'SpectralClustering': SpectralClustering(n_clusters=4, random_state=42),
        'DBSCAN': DBSCAN(eps=0.5, min_samples=5),
        'HDBSCAN': HDBSCAN(min_cluster_size=10),
        'OPTICS': OPTICS(min_samples=5),
        'AffinityPropagation': AffinityPropagation(random_state=42),
        'Birch': Birch(n_clusters=4),
        'GaussianMixture': GaussianMixture(n_components=4, random_state=42)
    }
    return algorithms

def plot_results(X, labels, algo_name, time_taken):
    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(X[:, 0], X[:, 1], c=labels, cmap='viridis', alpha=0.6, edgecolors='k')
    plt.colorbar(scatter, label='Cluster')
    plt.title(f'{algo_name} (Time: {time_taken:.4f}s)')
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.grid(True)
    plt.tight_layout()
    plt.show()

def main():
    datasets = generate_toy_datasets()
    algorithms = get_algorithms()
    
    # Scale data for algorithms that benefit from scaling
    scaler = StandardScaler()
    
    for dataset_name, X in datasets.items():
        print(f"\nProcessing dataset: {dataset_name}")
        
        # Scale data
        X_scaled = scaler.fit_transform(X)
        
        for algo_name, algo in algorithms.items():
            try:
                start_time = time.time()
                algo.fit(X_scaled)
                labels = algo.labels_
                end_time = time.time()
                time_taken = end_time - start_time
                
                # Handle cases where labels might be -1 (noise) or None
                if labels is None:
                    labels = np.zeros(len(X), dtype=int)
                
                plot_results(X, labels, algo_name, time_taken)
                
            except Exception as e:
                print(f"Error running {algo_name} on {dataset_name}: {e}")

if __name__ == "__main__":
    main()