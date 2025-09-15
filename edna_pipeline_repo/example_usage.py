#!/usr/bin/env python3
"""
Example usage of the eDNA AI pipeline components.
This script demonstrates how to use the main modules.
"""

import numpy as np
import pandas as pd
from edna_ai import kmers, embeddings, cluster, diversity

def main():
    """Run example analysis."""
    print("🧬 eDNA AI Pipeline Example\n")
    
    # Sample sequences
    sequences = [
        "ACGTACGTACGTACGTACGTACGTACGTACGT",
        "CGATCGATCGATCGATCGATCGATCGATCGAT", 
        "TGCATGCATGCATGCATGCATGCATGCATGCA",
        "ACGTGCATACGTGCATACGTGCATACGTGCAT",
        "CGATACGTCGATACGTCGATACGTCGATACGT"
    ]
    
    sequence_ids = [f"seq_{i+1}" for i in range(len(sequences))]
    
    print(f"📊 Analyzing {len(sequences)} sequences...")
    
    # 1. Extract k-mer features
    print("\n1. Extracting k-mer features...")
    kmer_features = kmers.extract_kmers(sequences, k=6)
    print(f"   ✅ K-mer features shape: {kmer_features.shape}")
    
    # 2. Create embeddings
    print("\n2. Creating sequence embeddings...")
    embedder = embeddings.KmerEmbedder(k=6)
    embedded_sequences = embedder.encode(sequences)
    print(f"   ✅ Embeddings shape: {embedded_sequences.shape}")
    
    # 3. Cluster sequences
    print("\n3. Clustering sequences...")
    clusterer = cluster.ClusterPipeline(
        umap_params={"n_neighbors": 3, "min_dist": 0.1, "n_components": 2},
        cluster_params={"min_cluster_size": 2}
    )
    
    cluster_results = clusterer.fit_predict(embedded_sequences, sequence_ids)
    print(f"   ✅ Clustering complete!")
    print(f"   📈 Cluster summary:")
    
    summary = clusterer.get_summary()
    for key, value in summary.items():
        if key != "cluster_sizes":
            print(f"      {key}: {value}")
    
    # 4. Calculate diversity (mock abundance data)
    print("\n4. Calculating diversity metrics...")
    # Create mock abundance data
    abundance_data = np.random.poisson(10, size=(3, len(sequences)))
    abundance_df = pd.DataFrame(
        abundance_data, 
        index=[f"sample_{i+1}" for i in range(3)],
        columns=sequence_ids
    )
    
    alpha_div = diversity.alpha_diversity(abundance_df)
    print(f"   ✅ Diversity metrics calculated!")
    print(f"   📊 Shannon diversity by sample:")
    for sample, shannon in alpha_div["shannon"].items():
        print(f"      {sample}: {shannon:.2f}")
    
    print("\n🎉 Example analysis complete!")
    print("\nNext steps:")
    print("- Add your own FASTA/FASTQ files to data/raw/")
    print("- Modify configs/config.yaml for your analysis")
    print("- Run the full Snakemake pipeline: cd pipeline && snakemake -c all")

if __name__ == "__main__":
    main()
