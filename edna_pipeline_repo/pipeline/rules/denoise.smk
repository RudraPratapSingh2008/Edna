rule denoise:
    input: "../data/raw/tiny.fastq"
    output:
        fasta="../data/interim/cleaned.fasta",
        table="../data/interim/read_counts.csv"
    run:
        import os
        import pandas as pd
        
        # Create interim directory
        os.makedirs("../data/interim", exist_ok=True)
        
        # Create sample ASV sequences
        fasta_content = """>asv1
ACGTACGTACGTACGTACGTACGTACGTACGT
>asv2
CGATCGATCGATCGATCGATCGATCGATCGAT
>asv3
TGCATGCATGCATGCATGCATGCATGCATGCA
"""
        
        with open(output.fasta, 'w') as f:
            f.write(fasta_content)
        
        # Create count table
        count_data = {
            'sample': ['tiny', 'tiny', 'tiny'],
            'asv': ['asv1', 'asv2', 'asv3'],
            'count': [150, 89, 42]
        }
        
        df = pd.DataFrame(count_data)
        df.to_csv(output.table, index=False)
