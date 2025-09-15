"""Novelty detection for eDNA sequences."""

from typing import List, Tuple, Optional
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.covariance import EllipticEnvelope
from sklearn.svm import OneClassSVM

def reconstruction_error(
    original: np.ndarray,
    reconstructed: np.ndarray
) -> np.ndarray:
    """Calculate reconstruction error for each sample."""
    return np.mean((original - reconstructed) ** 2, axis=1)

def distance_to_centroids(
    X: np.ndarray,
    centroids: np.ndarray,
    metric: str = "euclidean"
) -> np.ndarray:
    """Calculate minimum distance to known cluster centroids."""
    if metric == "euclidean":
        distances = np.array([
            np.min([np.linalg.norm(x - c) for c in centroids])
            for x in X
        ])
    elif metric == "cosine":
        # Cosine distance
        distances = np.array([
            np.min([
                1 - np.dot(x, c) / (np.linalg.norm(x) * np.linalg.norm(c))
                for c in centroids
            ])
            for x in X
        ])
    else:
        raise ValueError(f"Unknown metric: {metric}")
    
    return distances

def cluster_isolation_score(
    X: np.ndarray,
    labels: np.ndarray
) -> np.ndarray:
    """Calculate isolation score based on cluster membership."""
    scores = np.zeros(len(X))
    
    unique_labels = np.unique(labels)
    for label in unique_labels:
        if label == -1:  # Noise points
            mask = labels == label
            scores[mask] = 1.0  # Maximum novelty for noise
        else:
            mask = labels == label
            cluster_size = np.sum(mask)
            # Smaller clusters are more novel
            scores[mask] = 1.0 / (1.0 + cluster_size)
    
    return scores

def novelty_score(
    recon_error: np.ndarray,
    dist_to_known: np.ndarray,
    isolation_score: Optional[np.ndarray] = None,
    alpha: float = 0.4,
    beta: float = 0.4,
    gamma: float = 0.2
) -> np.ndarray:
    """
    Combine multiple novelty indicators into single score.
    
    Args:
        recon_error: Reconstruction error from autoencoder
        dist_to_known: Distance to known sequence centroids
        isolation_score: Cluster isolation score
        alpha: Weight for reconstruction error
        beta: Weight for distance to known
        gamma: Weight for isolation score
    """
    # Normalize components to [0, 1]
    recon_norm = (recon_error - np.min(recon_error)) / (np.max(recon_error) - np.min(recon_error) + 1e-8)
    dist_norm = (dist_to_known - np.min(dist_to_known)) / (np.max(dist_to_known) - np.min(dist_to_known) + 1e-8)
    
    if isolation_score is not None:
        iso_norm = (isolation_score - np.min(isolation_score)) / (np.max(isolation_score) - np.min(isolation_score) + 1e-8)
        return alpha * recon_norm + beta * dist_norm + gamma * iso_norm
    else:
        # Renormalize weights if no isolation score
        total_weight = alpha + beta
        return (alpha / total_weight) * recon_norm + (beta / total_weight) * dist_norm

class NoveltyDetector:
    """Comprehensive novelty detection for eDNA sequences."""
    
    def __init__(
        self,
        recon_threshold: float = 0.15,
        dist_threshold: float = 2.5,
        contamination: float = 0.1  # Expected fraction of outliers
    ):
        self.recon_threshold = recon_threshold
        self.dist_threshold = dist_threshold
        self.contamination = contamination
        
        # Outlier detection models
        self.isolation_forest = IsolationForest(
            contamination=contamination,
            random_state=42
        )
        self.elliptic_envelope = EllipticEnvelope(
            contamination=contamination,
            random_state=42
        )
        self.one_class_svm = OneClassSVM(nu=contamination)
        
        self.is_fitted = False
    
    def fit(self, X_known: np.ndarray, cluster_labels: Optional[np.ndarray] = None):
        """Fit novelty detectors on known sequences."""
        # Fit outlier detection models
        self.isolation_forest.fit(X_known)
        self.elliptic_envelope.fit(X_known)
        self.one_class_svm.fit(X_known)
        
        # Calculate cluster centroids if labels provided
        if cluster_labels is not None:
            self.centroids = []
            unique_labels = np.unique(cluster_labels)
            
            for label in unique_labels:
                if label != -1:  # Skip noise points
                    mask = cluster_labels == label
                    centroid = np.mean(X_known[mask], axis=0)
                    self.centroids.append(centroid)
            
            self.centroids = np.array(self.centroids)
        else:
            # Use overall mean as single centroid
            self.centroids = np.array([np.mean(X_known, axis=0)])
        
        self.is_fitted = True
    
    def predict_novelty(
        self,
        X: np.ndarray,
        reconstructed: Optional[np.ndarray] = None,
        cluster_labels: Optional[np.ndarray] = None
    ) -> pd.DataFrame:
        """Predict novelty scores for sequences."""
        if not self.is_fitted:
            raise ValueError("Must call fit() first")
        
        results = pd.DataFrame(index=range(len(X)))
        
        # Distance to known centroids
        results["dist_to_known"] = distance_to_centroids(X, self.centroids)
        
        # Reconstruction error (if available)
        if reconstructed is not None:
            results["reconstruction_error"] = reconstruction_error(X, reconstructed)
        else:
            results["reconstruction_error"] = 0.0
        
        # Cluster isolation (if available)
        if cluster_labels is not None:
            results["isolation_score"] = cluster_isolation_score(X, cluster_labels)
        else:
            results["isolation_score"] = 0.0
        
        # Outlier detection scores
        results["isolation_forest_score"] = self.isolation_forest.decision_function(X)
        results["elliptic_envelope_score"] = self.elliptic_envelope.decision_function(X)
        results["one_class_svm_score"] = self.one_class_svm.decision_function(X)
        
        # Binary predictions
        results["is_outlier_if"] = self.isolation_forest.predict(X) == -1
        results["is_outlier_ee"] = self.elliptic_envelope.predict(X) == -1
        results["is_outlier_svm"] = self.one_class_svm.predict(X) == -1
        
        # Combined novelty score
        results["novelty_score"] = novelty_score(
            results["reconstruction_error"].values,
            results["dist_to_known"].values,
            results["isolation_score"].values if cluster_labels is not None else None
        )
        
        # Binary novelty classification
        results["is_novel"] = (
            (results["dist_to_known"] > self.dist_threshold) |
            (results["reconstruction_error"] > self.recon_threshold) |
            results["is_outlier_if"]
        )
        
        return results
