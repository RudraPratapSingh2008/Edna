"""Clustering algorithms for eDNA sequence analysis."""

from typing import List, Optional, Tuple
import numpy as np
import pandas as pd
import umap
import hdbscan
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

def reduce_umap(
    X: np.ndarray,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    n_components: int = 2,
    random_state: int = 42,
    metric: str = "euclidean"
) -> np.ndarray:
    """Reduce dimensionality using UMAP."""
    reducer = umap.UMAP(
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        n_components=n_components,
        random_state=random_state,
        metric=metric
    )
    return reducer.fit_transform(X)

def cluster_hdbscan(
    X: np.ndarray,
    min_cluster_size: int = 20,
    min_samples: int = 10,
    metric: str = "euclidean"
) -> np.ndarray:
    """Cluster using HDBSCAN."""
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric=metric
    )
    labels = clusterer.fit_predict(X)
    return labels

def cluster_kmeans(
    X: np.ndarray,
    n_clusters: int,
    random_state: int = 42
) -> np.ndarray:
    """Cluster using K-means."""
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state)
    labels = kmeans.fit_predict(X)
    return labels

def find_optimal_clusters(
    X: np.ndarray,
    min_k: int = 2,
    max_k: int = 20,
    method: str = "silhouette"
) -> int:
    """Find optimal number of clusters."""
    if method == "silhouette":
        best_score = -1
        best_k = min_k
        
        for k in range(min_k, max_k + 1):
            labels = cluster_kmeans(X, k)
            if len(set(labels)) > 1:  # Need at least 2 clusters for silhouette
                score = silhouette_score(X, labels)
                if score > best_score:
                    best_score = score
                    best_k = k
        
        return best_k
    else:
        raise ValueError(f"Unknown method: {method}")

def to_df(labels: np.ndarray, ids: List[str]) -> pd.DataFrame:
    """Convert cluster labels to DataFrame."""
    if len(labels) != len(ids):
        raise ValueError("Length mismatch between labels and ids")
    
    return pd.DataFrame({
        "id": ids,
        "cluster": labels,
        "is_noise": labels == -1  # HDBSCAN uses -1 for noise
    })

def cluster_summary(labels: np.ndarray) -> dict:
    """Generate cluster summary statistics."""
    unique_labels = np.unique(labels)
    n_noise = np.sum(labels == -1) if -1 in unique_labels else 0
    n_clusters = len(unique_labels) - (1 if -1 in unique_labels else 0)
    
    cluster_sizes = {}
    for label in unique_labels:
        if label != -1:
            cluster_sizes[f"cluster_{label}"] = np.sum(labels == label)
    
    return {
        "n_sequences": len(labels),
        "n_clusters": n_clusters,
        "n_noise": n_noise,
        "noise_fraction": n_noise / len(labels) if len(labels) > 0 else 0,
        "cluster_sizes": cluster_sizes,
        "largest_cluster": max(cluster_sizes.values()) if cluster_sizes else 0,
        "smallest_cluster": min(cluster_sizes.values()) if cluster_sizes else 0
    }

class ClusterPipeline:
    """Complete clustering pipeline."""
    
    def __init__(
        self,
        umap_params: Optional[dict] = None,
        cluster_params: Optional[dict] = None
    ):
        self.umap_params = umap_params or {}
        self.cluster_params = cluster_params or {}
        
        self.reducer = None
        self.clusterer = None
        self.embeddings_2d = None
        self.labels = None
    
    def fit_predict(self, X: np.ndarray, sequence_ids: List[str]) -> pd.DataFrame:
        """Run complete clustering pipeline."""
        # Dimensionality reduction
        self.embeddings_2d = reduce_umap(X, **self.umap_params)
        
        # Clustering
        self.labels = cluster_hdbscan(self.embeddings_2d, **self.cluster_params)
        
        # Create result DataFrame
        result_df = to_df(self.labels, sequence_ids)
        
        # Add 2D coordinates
        result_df["umap_x"] = self.embeddings_2d[:, 0]
        result_df["umap_y"] = self.embeddings_2d[:, 1]
        
        return result_df
    
    def get_summary(self) -> dict:
        """Get clustering summary."""
        if self.labels is None:
            raise ValueError("Must call fit_predict first")
        
        return cluster_summary(self.labels)
