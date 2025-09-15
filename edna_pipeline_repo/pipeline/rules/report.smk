rule report:
    input:
        ann="../data/interim/annotations.csv",
        abund="../data/processed/abundance.csv"
    output: "../data/processed/reports/summary.json"
    run:
        import sys
        sys.path.append("../src")
        import pandas as pd
        import json
        from edna_ai.reporting import generate_report, save_summary
        
        # Load data
        annotations = pd.read_csv(input.ann)
        abundance = pd.read_csv(input.abund, index_col=0)
        
        # Create cluster summary (mock data)
        cluster_summary = {
            "n_sequences": len(annotations),
            "n_clusters": len(annotations["sequence_id"].unique()),
            "noise_fraction": 0.2
        }
        
        # Generate report
        report = generate_report(
            annotations=annotations,
            abundance=abundance,
            cluster_summary=cluster_summary,
            output_path=output[0]
        )
        
        print("📊 Report generated successfully!")
        print(f"   - Total sequences: {report['summary']['total_sequences']}")
        print(f"   - Annotation rate: {report['summary']['annotation_rate']:.2%}")
        print(f"   - Number of clusters: {report['summary']['n_clusters']}")
