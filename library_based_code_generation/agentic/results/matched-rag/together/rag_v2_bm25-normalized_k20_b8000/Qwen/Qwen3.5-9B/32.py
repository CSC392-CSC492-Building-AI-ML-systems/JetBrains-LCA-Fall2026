import numpy as np
import matplotlib.pyplot as plt
import time
import warnings
from sklearn.datasets import make_blobs
from sklearn.cluster import (
    MeanShift,
    MiniBatchKMeans,
    AgglomerativeClustering,
    SpectralClustering,
    DBSCAN,
    HDBSCAN,
    OPTICS,
    AffinityPropagation,
    Birch
)
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import kneighbors_graph

# Suppress warnings related to kneighbors_graph and other sklearn warnings
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn.neighbors")
warnings.filterwarnings("ignore", category=FutureWarning)

# Helper function to generate datasets
def generate_datasets():
    datasets = {}
    
    # 1. Noisy Circles
    X_circles, _ = make_blobs(n_samples=300, centers=3, cluster_std=0.6, random_state=0)
    X_circles = np.concatenate([X_circles, X_circles + np.random.normal(0, 0.5, X_circles.shape)] * 2)
    datasets['noisy_circles'] = X_circles
    
    # 2. Noisy Moons
    X_moons, _ = make_moons(n_samples=300, noise=0.25, random_state=0)
    datasets['noisy_moons'] = X_moons
    
    # 3. Blobs
    X_blobs, _ = make_blobs(n_samples=300, centers=4, cluster_std=0.6, random_state=0)
    datasets['blobs'] = X_blobs
    
    # 4. Anisotropically distributed data
    X_aniso = np.random.randn(300, 2)
    X_aniso[:, 0] *= 3
    X_aniso[:, 1] *= 0.5
    datasets['anisotropic'] = X_aniso
    
    # 5. Blobs with varied variances
    X_varied = np.vstack([
        make_blobs(n_samples=100, centers=[0, 0], cluster_std=0.1, random_state=0)[0],
        make_blobs(n_samples=100, centers=[5, 5], cluster_std=2.0, random_state=0)[0],
        make_blobs(n_samples=100, centers=[2.5, 2.5], cluster_std=0.5, random_state=0)[0]
    ])
    datasets['varied_variance'] = X_varied
    
    # 6. No structure
    X_no_structure = np.random.randn(300, 2)
    datasets['no_structure'] = X_no_structure
    
    return datasets

# Helper function to run clustering algorithms
def run_clustering(X, algorithm_name, params=None):
    if params is None:
        params = {}
    
    start_time = time.time()
    
    try:
        if algorithm_name == 'MeanShift':
            model = MeanShift(bandwidth=1.0)
        elif algorithm_name == 'MiniBatchKMeans':
            model = MiniBatchKMeans(n_clusters=4, random_state=0, **params)
        elif algorithm_name == 'AgglomerativeClustering':
            model = AgglomerativeClustering(n_clusters=4, **params)
        elif algorithm_name == 'SpectralClustering':
            model = SpectralClustering(n_clusters=4, random_state=0, **params)
        elif algorithm_name == 'DBSCAN':
            model = DBSCAN(eps=0.5, min_samples=5, **params)
        elif algorithm_name == 'HDBSCAN':
            model = HDBSCAN(min_cluster_size=5, metric='euclidean')
        elif algorithm_name == 'OPTICS':
            model = OPTICS(min_samples=5, **params)
        elif algorithm_name == 'AffinityPropagation':
            model = AffinityPropagation(random_state=0, **params)
        elif algorithm_name == 'Birch':
            model = Birch(n_clusters=4, **params)
        elif algorithm_name == 'GaussianMixture':
            model = GaussianMixture(n_components=4, random_state=0)
        else:
            raise ValueError(f"Unknown algorithm: {algorithm_name}")
        
        model.fit(X)
        labels = model.labels_
        end_time = time.time()
        return labels, end_time - start_time, None
    except Exception as e:
        end_time = time.time()
        return None, end_time - start_time, str(e)

# Helper function to visualize results
def visualize_clustering(X, labels, time_taken, dataset_name, algo_name):
    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(X[:, 0], X[:, 1], c=labels, cmap='viridis', alpha=0.6, edgecolors='w', s=50)
    plt.colorbar(scatter, label='Cluster Label')
    plt.title(f'{dataset_name} - {algo_name} (Time: {time_taken:.4f}s)')
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

# Main execution
if __name__ == "__main__":
    datasets = generate_datasets()
    algorithms = [
        'MeanShift',
        'MiniBatchKMeans',
        'AgglomerativeClustering',
        'SpectralClustering',
        'DBSCAN',
        'HDBSCAN',
        'OPTICS',
        'AffinityPropagation',
        'Birch',
        'GaussianMixture'
    ]
    
    # Scale data for algorithms that are sensitive to scale
    scaler = StandardScaler()
    
    for dataset_name, X in datasets.items():
        print(f"\nProcessing dataset: {dataset_name}")
        
        # Scale data
        X_scaled = scaler.fit_transform(X)
        
        for algo in algorithms:
            print(f"  Running {algo}...")
            labels, time_taken, error = run_clustering(X_scaled, algo)
            
            if labels is not None:
                visualize_clustering(X_scaled, labels, time_taken, dataset_name, algo)
            else:
                print(f"    Error: {error}")