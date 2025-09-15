rule abundance:
    input:
        counts="../data/interim/read_counts.csv",
        clusters="../data/interim/clusters.csv"
    output: "../data/processed/abundance.csv"
    run:
        import sys
        sys.path.append("../src")
        import pandas as pd
        from edna_ai.abundance import AbundanceEstimator
        
        # Load data
        counts = pd.read_csv(input.counts)
        clusters = pd.read_csv(input.clusters)
        
        # Pivot counts to get sample x ASV matrix
        abundance_matrix = counts.pivot(index='sample', columns='asv', values='count').fillna(0)
        
        # Estimate abundance
        estimator = AbundanceEstimator(normalization="relative")
        abundance_results = estimator.estimate(abundance_matrix)
        
        # Save relative abundance
        import os
        os.makedirs(os.path.dirname(output[0]), exist_ok=True)
        abundance_results["relative_abundance"].to_csv(output[0])
