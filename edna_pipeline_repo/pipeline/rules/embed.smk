rule embed:
    input:
        fasta="../data/interim/cleaned.fasta"
    output:
        "../data/interim/embeddings.npy"
    run:
        import sys
        sys.path.append("../src")
        from edna_ai.io import read_fasta
        from edna_ai.embeddings import KmerEmbedder
        import numpy as np
        
        # Read sequences
        sequences = read_fasta(input.fasta)
        seq_data = [seq[1] for seq in sequences]
        
        # Create embeddings
        embedder = KmerEmbedder(k=6)
        embeddings = embedder.encode(seq_data)
        
        # Save embeddings
        import os
        os.makedirs(os.path.dirname(output[0]), exist_ok=True)
        np.save(output[0], embeddings)
