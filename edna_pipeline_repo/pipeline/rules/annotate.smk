rule annotate:
    input:
        clusters="../data/interim/clusters.csv",
        fasta="../data/interim/cleaned.fasta"
    output: "../data/interim/annotations.csv"
    run:
        import sys
        sys.path.append("../src")
        import pandas as pd
        from edna_ai.io import read_fasta
        
        # Read data
        clusters = pd.read_csv(input.clusters)
        sequences = read_fasta(input.fasta)
        
        # Create simple annotations (placeholder)
        annotations = []
        for i, (seq_id, seq) in enumerate(sequences):
            # Simple taxonomy assignment based on sequence content
            if "ACGT" in seq[:10]:
                taxonomy = "Bacteria;Proteobacteria"
            elif "CGAT" in seq[:10]:
                taxonomy = "Bacteria;Firmicutes"
            else:
                taxonomy = "Unknown"
            
            annotations.append({
                "sequence_id": seq_id,
                "final_annotation": taxonomy,
                "method": "simple_pattern",
                "confidence": 0.8
            })
        
        # Save annotations
        import os
        os.makedirs(os.path.dirname(output[0]), exist_ok=True)
        pd.DataFrame(annotations).to_csv(output[0], index=False)
