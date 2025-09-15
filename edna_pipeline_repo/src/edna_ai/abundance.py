"""Abundance estimation and normalization for eDNA data."""

from typing import Optional, List, Dict
import pandas as pd
import numpy as np
from scipy import stats
from sklearn.preprocessing import StandardScaler

def clr_transform(df: pd.DataFrame, pseudocount: float = 1e-6) -> pd.DataFrame:
    """
    Centered log-ratio (CLR) transformation for compositional data.
    
    Args:
        df: DataFrame with samples as rows, taxa as columns
        pseudocount: Small value to add before log transformation
    """
    # Add pseudocount to avoid log(0)
    data = df.values + pseudocount
    
    # Calculate geometric mean for each sample
    log_data = np.log(data)
    geom_means = np.mean(log_data, axis=1, keepdims=True)
    
    # CLR transformation
    clr_data = log_data - geom_means
    
    return pd.DataFrame(clr_data, index=df.index, columns=df.columns)

def rarefy_counts(
    counts: pd.DataFrame,
    min_depth: Optional[int] = None,
    random_state: int = 42
) -> pd.DataFrame:
    """
    Rarefy count data to equal sampling depth.
    
    Args:
        counts: DataFrame with samples as rows, taxa as columns
        min_depth: Minimum depth for rarefaction (uses minimum sample depth if None)
        random_state: Random seed for reproducibility
    """
    np.random.seed(random_state)
    
    # Calculate sampling depths
    sample_depths = counts.sum(axis=1)
    
    if min_depth is None:
        min_depth = int(sample_depths.min())
    
    if min_depth <= 0:
        raise ValueError("Minimum depth must be positive")
    
    # Filter samples with insufficient depth
    valid_samples = sample_depths >= min_depth
    if not valid_samples.any():
        raise ValueError("No samples have sufficient depth")
    
    filtered_counts = counts[valid_samples].copy()
    rarefied_data = []
    
    # Rarefy each sample
    for sample_idx, (sample_name, row) in enumerate(filtered_counts.iterrows()):
        # Create probability vector
        total_counts = row.sum()
        if total_counts < min_depth:
            continue
        
        probabilities = row.values / total_counts
        
        # Multinomial sampling
        rarefied_counts = np.random.multinomial(min_depth, probabilities)
        rarefied_data.append(rarefied_counts)
    
    rarefied_df = pd.DataFrame(
        rarefied_data,
        index=filtered_counts.index,
        columns=filtered_counts.columns
    )
    
    return rarefied_df

class AbundanceEstimator:
    """Comprehensive abundance estimation pipeline."""
    
    def __init__(
        self,
        normalization: str = "clr",
        min_count: int = 1,
        min_prevalence: float = 0.05
    ):
        self.normalization = normalization
        self.min_count = min_count
        self.min_prevalence = min_prevalence
    
    def filter_low_abundance(self, counts: pd.DataFrame) -> pd.DataFrame:
        """Filter low-abundance and low-prevalence taxa."""
        # Filter by minimum count
        abundant_mask = (counts >= self.min_count).any(axis=0)
        
        # Filter by prevalence (fraction of samples where taxon is present)
        prevalence = (counts > 0).sum(axis=0) / len(counts)
        prevalent_mask = prevalence >= self.min_prevalence
        
        # Combine filters
        keep_mask = abundant_mask & prevalent_mask
        
        return counts.loc[:, keep_mask]
    
    def normalize(self, counts: pd.DataFrame) -> pd.DataFrame:
        """Apply normalization to count data."""
        if self.normalization == "clr":
            return clr_transform(counts)
        elif self.normalization == "relative":
            return counts.div(counts.sum(axis=1), axis=0)
        elif self.normalization == "log":
            return np.log1p(counts)
        elif self.normalization == "none":
            return counts
        else:
            raise ValueError(f"Unknown normalization: {self.normalization}")
    
    def estimate(self, raw_counts: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        """Run complete abundance estimation pipeline."""
        # Filter low abundance
        filtered_counts = self.filter_low_abundance(raw_counts)
        
        # Normalize
        normalized_abundance = self.normalize(filtered_counts)
        
        # Calculate relative abundance
        relative_abundance = filtered_counts.div(filtered_counts.sum(axis=1), axis=0)
        
        return {
            "raw_counts": raw_counts,
            "filtered_counts": filtered_counts,
            "normalized_abundance": normalized_abundance,
            "relative_abundance": relative_abundance
        }
