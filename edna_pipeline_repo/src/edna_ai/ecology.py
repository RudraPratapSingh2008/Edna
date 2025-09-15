"""Ecological analysis for eDNA communities."""

from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import pandas as pd
import networkx as nx
from scipy.stats import pearsonr, spearmanr
from itertools import combinations

def correlation_network(
    abundance: pd.DataFrame,
    method: str = "pearson",
    threshold: float = 0.5,
    p_threshold: float = 0.05
) -> nx.Graph:
    """
    Build co-occurrence network based on correlations.
    
    Args:
        abundance: DataFrame with samples as rows, taxa as columns
        method: Correlation method ('pearson', 'spearman')
        threshold: Minimum correlation coefficient threshold
        p_threshold: Maximum p-value threshold
    """
    G = nx.Graph()
    
    # Add all taxa as nodes
    taxa = abundance.columns.tolist()
    G.add_nodes_from(taxa)
    
    # Calculate pairwise correlations
    for taxon1, taxon2 in combinations(taxa, 2):
        x = abundance[taxon1].values
        y = abundance[taxon2].values
        
        # Skip if either taxon has no variation
        if np.var(x) == 0 or np.var(y) == 0:
            continue
        
        # Calculate correlation
        if method == "pearson":
            corr, p_val = pearsonr(x, y)
        elif method == "spearman":
            corr, p_val = spearmanr(x, y)
        else:
            raise ValueError(f"Unknown correlation method: {method}")
        
        # Add edge if significant and above threshold
        if abs(corr) >= threshold and p_val <= p_threshold:
            G.add_edge(taxon1, taxon2, weight=float(corr), p_value=float(p_val))
    
    return G

def simple_correlation_network(
    abundance: pd.DataFrame,
    threshold: float = 0.5
) -> nx.Graph:
    """Build simple correlation network."""
    corr = abundance.corr().fillna(0.0)
    
    G = nx.Graph()
    
    for i, taxon_a in enumerate(corr.columns):
        for j, taxon_b in enumerate(corr.columns):
            if j <= i:
                continue
            
            corr_val = corr.iloc[i, j]
            if abs(corr_val) >= threshold:
                G.add_edge(taxon_a, taxon_b, weight=float(corr_val))
    
    return G

def network_properties(G: nx.Graph) -> Dict[str, float]:
    """Calculate network topology properties."""
    if len(G.nodes()) == 0:
        return {"n_nodes": 0, "n_edges": 0}
    
    props = {
        "n_nodes": len(G.nodes()),
        "n_edges": len(G.edges()),
        "density": nx.density(G),
        "n_components": nx.number_connected_components(G)
    }
    
    # Additional metrics for connected graphs
    if nx.is_connected(G):
        props.update({
            "diameter": nx.diameter(G),
            "average_path_length": nx.average_shortest_path_length(G),
            "clustering_coefficient": nx.average_clustering(G)
        })
    else:
        # For disconnected graphs, calculate for largest component
        largest_cc = max(nx.connected_components(G), key=len, default=set())
        if len(largest_cc) > 1:
            largest_subgraph = G.subgraph(largest_cc)
            props.update({
                "largest_component_size": len(largest_cc),
                "largest_component_clustering": nx.average_clustering(largest_subgraph)
            })
    
    return props

def detect_modules(G: nx.Graph, method: str = "louvain") -> Dict[str, int]:
    """Detect community modules in network."""
    if method == "louvain":
        try:
            import community as community_louvain
            partition = community_louvain.best_partition(G)
            return partition
        except ImportError:
            # Fallback to simple connected components
            modules = {}
            for i, component in enumerate(nx.connected_components(G)):
                for node in component:
                    modules[node] = i
            return modules
    else:
        raise ValueError(f"Unknown method: {method}")

class EcologicalAnalyzer:
    """Comprehensive ecological analysis pipeline."""
    
    def __init__(
        self,
        network_method: str = "sparcc",
        correlation_threshold: float = 0.5,
        p_threshold: float = 0.05
    ):
        self.network_method = network_method
        self.correlation_threshold = correlation_threshold
        self.p_threshold = p_threshold
    
    def analyze(
        self,
        abundance: pd.DataFrame,
        metadata: Optional[pd.DataFrame] = None
    ) -> Dict[str, Any]:
        """Run complete ecological analysis."""
        results = {}
        
        # Co-occurrence network
        if self.network_method == "pearson":
            network = correlation_network(abundance, "pearson", self.correlation_threshold, self.p_threshold)
        elif self.network_method == "spearman":
            network = correlation_network(abundance, "spearman", self.correlation_threshold, self.p_threshold)
        else:
            network = simple_correlation_network(abundance, self.correlation_threshold)
        
        results["network"] = network
        results["network_properties"] = network_properties(network)
        
        # Community detection
        if len(network.nodes()) > 0:
            results["modules"] = detect_modules(network)
        else:
            results["modules"] = {}
        
        # Environmental associations (if metadata available)
        if metadata is not None:
            results["environmental_associations"] = self._analyze_environmental_associations(
                abundance, metadata
            )
        
        return results
    
    def _analyze_environmental_associations(
        self,
        abundance: pd.DataFrame,
        metadata: pd.DataFrame
    ) -> Dict[str, pd.DataFrame]:
        """Analyze associations between taxa and environmental variables."""
        associations = {}
        
        # Align samples
        common_samples = abundance.index.intersection(metadata.index)
        if len(common_samples) == 0:
            return associations
        
        abundance_aligned = abundance.loc[common_samples]
        metadata_aligned = metadata.loc[common_samples]
        
        # For each numeric environmental variable
        numeric_cols = metadata_aligned.select_dtypes(include=[np.number]).columns
        
        for env_var in numeric_cols:
            env_values = metadata_aligned[env_var].values
            
            if np.var(env_values) == 0:  # Skip constant variables
                continue
            
            correlations = []
            for taxon in abundance_aligned.columns:
                taxon_abundance = abundance_aligned[taxon].values
                
                if np.var(taxon_abundance) > 0:
                    try:
                        corr, p_val = pearsonr(env_values, taxon_abundance)
                        correlations.append({
                            "taxon": taxon,
                            "correlation": corr,
                            "p_value": p_val,
                            "significant": p_val < 0.05
                        })
                    except Exception:
                        continue
            
            if correlations:
                associations[env_var] = pd.DataFrame(correlations)
        
        return associations
