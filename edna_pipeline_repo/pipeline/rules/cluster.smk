rule cluster:
    input: "../data/interim/embeddings.npy"
    output: "../data/interim/clusters.csv"
    run:
        import sys
        sys.path.append("../src")
        import numpy as np
        import pandas as pd
        
        # Load embeddings
        embeddings = np.load(input[0])
        
        # Create sequence IDs
        sequence_ids = [f"seq_{i+1}" for i in range(len(embeddings))]
        
        # For small datasets, use simple clustering without UMAP
        if len(embeddings) <= 5:
            from sklearn.cluster import KMeans
            # Use K-means for small datasets
            kmeans = KMeans(n_clusters=min(2, len(embeddings)), random_state=42, n_init=10)
            labels = kmeans.fit_predict(embeddings)
            
            # Create simple 2D projection using PCA
            from sklearn.decomposition import PCA
            pca = PCA(n_components=2)
            embeddings_2d = pca.fit_transform(embeddings)
            
        else:
            # Use full pipeline for larger datasets
            from edna_ai.cluster import ClusterPipeline
            clusterer = ClusterPipeline(
                umap_params={"n_neighbors": min(5, len(embeddings)-1), "min_dist": 0.1, "n_components": 2},
                cluster_params={"min_cluster_size": 2}
            )
            cluster_results = clusterer.fit_predict(embeddings, sequence_ids)
            
            # Save results
            import os
            os.makedirs(os.path.dirname(output[0]), exist_ok=True)
            cluster_results.to_csv(output[0], index=False)
            return
        
        # Create results DataFrame for small datasets
        cluster_results = pd.DataFrame({
            "id": sequence_ids,
            "cluster": labels,
            "is_noise": [False] * len(labels),
            "umap_x": embeddings_2d[:, 0],
            "umap_y": embeddings_2d[:, 1]
        })
        
        # Save results
        import os
        os.makedirs(os.path.dirname(output[0]), exist_ok=True)
        cluster_results.to_csv(output[0], index=False)
