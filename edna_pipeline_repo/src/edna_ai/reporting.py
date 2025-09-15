"""Reporting and visualization utilities."""

from pathlib import Path
from typing import Dict, Any, List, Optional
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

def save_summary(path: str | Path, **kwargs):
    """Save summary data as JSON."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    
    # Convert numpy arrays to lists for JSON serialization
    serializable_data = {}
    for key, value in kwargs.items():
        if isinstance(value, np.ndarray):
            serializable_data[key] = value.tolist()
        elif isinstance(value, np.integer):
            serializable_data[key] = int(value)
        elif isinstance(value, np.floating):
            serializable_data[key] = float(value)
        else:
            serializable_data[key] = value
    
    with open(path, 'w') as f:
        json.dump(serializable_data, f, indent=2, default=str)

def create_abundance_plots(
    abundance: pd.DataFrame,
    annotations: Optional[pd.DataFrame] = None,
    output_dir: str | Path = "plots"
) -> Dict[str, str]:
    """Create abundance visualization plots."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    plot_paths = {}
    
    # 1. Stacked bar chart of relative abundance
    relative_abundance = abundance.div(abundance.sum(axis=1), axis=0)
    
    fig = px.bar(
        relative_abundance.T,
        title="Relative Abundance by Sample",
        labels={"value": "Relative Abundance", "index": "Taxa"}
    )
    fig.update_layout(showlegend=True)
    
    abundance_plot_path = output_dir / "abundance_stacked.html"
    fig.write_html(abundance_plot_path)
    plot_paths["abundance_stacked"] = str(abundance_plot_path)
    
    # 2. Diversity comparison
    from .diversity import alpha_diversity
    alpha_div = alpha_diversity(abundance)
    
    fig = px.bar(
        x=alpha_div.index,
        y=alpha_div["shannon"],
        title="Shannon Diversity by Sample",
        labels={"x": "Sample", "y": "Shannon Diversity"}
    )
    
    diversity_plot_path = output_dir / "diversity_comparison.html"
    fig.write_html(diversity_plot_path)
    plot_paths["diversity"] = str(diversity_plot_path)
    
    # 3. Abundance heatmap
    fig = px.imshow(
        relative_abundance.values,
        x=relative_abundance.columns,
        y=relative_abundance.index,
        title="Abundance Heatmap",
        color_continuous_scale="Viridis"
    )
    
    heatmap_plot_path = output_dir / "abundance_heatmap.html"
    fig.write_html(heatmap_plot_path)
    plot_paths["heatmap"] = str(heatmap_plot_path)
    
    return plot_paths

def create_cluster_plots(
    embeddings_2d: np.ndarray,
    cluster_labels: np.ndarray,
    sequence_ids: List[str],
    annotations: Optional[pd.DataFrame] = None,
    output_dir: str | Path = "plots"
) -> Dict[str, str]:
    """Create clustering visualization plots."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    plot_paths = {}
    
    # Prepare data
    plot_df = pd.DataFrame({
        "x": embeddings_2d[:, 0],
        "y": embeddings_2d[:, 1],
        "cluster": cluster_labels,
        "sequence_id": sequence_ids,
        "is_noise": cluster_labels == -1
    })
    
    # Add annotations if available
    if annotations is not None:
        plot_df = plot_df.merge(
            annotations[["sequence_id", "final_annotation"]],
            on="sequence_id",
            how="left"
        )
        color_col = "final_annotation"
    else:
        color_col = "cluster"
    
    # 1. UMAP scatter plot colored by cluster
    fig = px.scatter(
        plot_df,
        x="x",
        y="y",
        color=color_col,
        hover_data=["sequence_id"],
        title="UMAP Embedding with Clusters",
        labels={"x": "UMAP 1", "y": "UMAP 2"}
    )
    
    cluster_plot_path = output_dir / "cluster_plot.html"
    fig.write_html(cluster_plot_path)
    plot_paths["cluster_plot"] = str(cluster_plot_path)
    
    return plot_paths

def generate_report(
    annotations: pd.DataFrame,
    abundance: pd.DataFrame,
    cluster_summary: Dict[str, Any],
    novelty_results: Optional[pd.DataFrame] = None,
    output_path: str | Path = "report.json"
) -> Dict[str, Any]:
    """Generate comprehensive analysis report."""
    
    report = {
        "summary": {
            "total_sequences": len(annotations),
            "annotated_sequences": len(annotations[annotations["final_annotation"] != "Unknown"]),
            "unknown_sequences": len(annotations[annotations["final_annotation"] == "Unknown"]),
            "annotation_rate": len(annotations[annotations["final_annotation"] != "Unknown"]) / len(annotations),
            "n_clusters": cluster_summary.get("n_clusters", 0),
            "noise_fraction": cluster_summary.get("noise_fraction", 0.0)
        },
        "annotation_methods": {
            method: len(annotations[annotations["method"] == method])
            for method in annotations["method"].unique()
        },
        "taxonomy_distribution": annotations["final_annotation"].value_counts().to_dict(),
        "cluster_info": cluster_summary
    }
    
    # Add novelty information if available
    if novelty_results is not None:
        novel_count = len(novelty_results[novelty_results["is_novel"]])
        report["novelty"] = {
            "novel_sequences": novel_count,
            "novel_fraction": novel_count / len(novelty_results),
            "mean_novelty_score": float(novelty_results["novelty_score"].mean()),
            "high_novelty_threshold": float(novelty_results["novelty_score"].quantile(0.95))
        }
    
    # Save report
    save_summary(output_path, **report)
    
    return report
