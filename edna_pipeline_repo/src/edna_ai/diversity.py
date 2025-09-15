"""Diversity metrics for eDNA analysis."""

from typing import Dict, List, Optional
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from scipy.stats import entropy
from sklearn.metrics.pairwise import pairwise_distances

def shannon_diversity(counts: np.ndarray) -> float:
    """Calculate Shannon diversity index."""
    # Convert to proportions
    proportions = counts / (counts.sum() + 1e-12)
    
    # Remove zeros
    proportions = proportions[proportions > 0]
    
    # Shannon entropy
    return float(-np.sum(proportions * np.log(proportions)))

def simpson_diversity(counts: np.ndarray) -> float:
    """Calculate Simpson diversity index."""
    total = counts.sum()
    if total == 0:
        return 0.0
    
    proportions = counts / total
    return float(1.0 - np.sum(proportions ** 2))

def observed_richness(counts: np.ndarray) -> int:
    """Calculate observed species richness."""
    return int(np.sum(counts > 0))

def pielou_evenness(counts: np.ndarray) -> float:
    """Calculate Pielou's evenness index."""
    richness = observed_richness(counts)
    if richness <= 1:
        return 0.0
    
    shannon = shannon_diversity(counts)
    return shannon / np.log(richness)

def chao1_richness(counts: np.ndarray) -> float:
    """Estimate total richness using Chao1 estimator."""
    observed = observed_richness(counts)
    
    # Count singletons and doubletons
    singletons = np.sum(counts == 1)
    doubletons = np.sum(counts == 2)
    
    if doubletons == 0:
        # Use modified formula when no doubletons
        chao1 = observed + (singletons * (singletons - 1)) / (2 * (doubletons + 1))
    else:
        chao1 = observed + (singletons ** 2) / (2 * doubletons)
    
    return float(max(chao1, observed))

def alpha_diversity(counts: pd.DataFrame) -> pd.DataFrame:
    """Calculate alpha diversity metrics for all samples."""
    metrics = []
    
    for sample_idx, (sample_name, sample_counts) in enumerate(counts.iterrows()):
        sample_array = sample_counts.values
        
        metrics.append({
            "sample": sample_name,
            "observed_richness": observed_richness(sample_array),
            "shannon": shannon_diversity(sample_array),
            "simpson": simpson_diversity(sample_array),
            "pielou_evenness": pielou_evenness(sample_array),
            "chao1": chao1_richness(sample_array),
            "total_reads": int(sample_array.sum())
        })
    
    return pd.DataFrame(metrics).set_index("sample")

def beta_diversity(
    counts: pd.DataFrame,
    metric: str = "braycurtis"
) -> pd.DataFrame:
    """Calculate beta diversity between samples."""
    # Calculate pairwise distances
    distances = pairwise_distances(counts.values, metric=metric)
    
    # Convert to DataFrame
    distance_df = pd.DataFrame(
        distances,
        index=counts.index,
        columns=counts.index
    )
    
    return distance_df

def effective_number_of_species(counts: np.ndarray, q: float = 1.0) -> float:
    """
    Calculate effective number of species (Hill numbers).
    
    Args:
        counts: Species abundance vector
        q: Diversity order (0=richness, 1=Shannon, 2=Simpson)
    """
    proportions = counts / (counts.sum() + 1e-12)
    proportions = proportions[proportions > 0]
    
    if len(proportions) == 0:
        return 0.0
    
    if q == 0:
        return float(len(proportions))  # Species richness
    elif q == 1:
        # Shannon diversity (limit as q approaches 1)
        shannon = -np.sum(proportions * np.log(proportions))
        return float(np.exp(shannon))
    else:
        # General Hill number
        if np.any(proportions <= 0):
            return 0.0
        hill = np.sum(proportions ** q) ** (1 / (1 - q))
        return float(hill)

class DiversityAnalyzer:
    """Comprehensive diversity analysis."""
    
    def __init__(self, rarefaction_depth: Optional[int] = None):
        self.rarefaction_depth = rarefaction_depth
    
    def analyze(self, counts: pd.DataFrame, metadata: Optional[pd.DataFrame] = None) -> Dict[str, pd.DataFrame]:
        """Run complete diversity analysis."""
        results = {}
        
        # Alpha diversity
        results["alpha_diversity"] = alpha_diversity(counts)
        
        # Beta diversity (multiple metrics)
        for metric in ["braycurtis", "jaccard", "euclidean"]:
            try:
                results[f"beta_diversity_{metric}"] = beta_diversity(counts, metric)
            except Exception as e:
                print(f"Warning: Could not calculate {metric} beta diversity: {e}")
        
        # Hill numbers
        hill_numbers = []
        for sample_idx, (sample_name, sample_counts) in enumerate(counts.iterrows()):
            sample_array = sample_counts.values
            
            hill_numbers.append({
                "sample": sample_name,
                "hill_q0": effective_number_of_species(sample_array, q=0),
                "hill_q1": effective_number_of_species(sample_array, q=1),
                "hill_q2": effective_number_of_species(sample_array, q=2)
            })
        
        results["hill_numbers"] = pd.DataFrame(hill_numbers).set_index("sample")
        
        return results
