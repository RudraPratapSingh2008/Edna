#!/usr/bin/env python3
"""Test the fixed ML pipeline"""

from src.edna_ai.fast_ml_pipeline import FastMLPipeline

def test_pipeline():
    print("🧬 Testing Fixed ML Pipeline...")
    
    # Create pipeline
    pipeline = FastMLPipeline()
    
    # Test sequences
    test_sequences = [
        'ATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCG',
        'GCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAG',
        'CCGGCCGGCCGGCCGGCCGGCCGGCCGGCCGGCCGGCCGGCCGGCCGGCCGGCCGGCCGGCCGGCCGGCCGGCCGGCCGGCCGGCCGGCCGGCCGGCCGGCCGGCCGGCCGGCCGGCCGGCCGGCCGGCCGGCCGGCCGGCCGG',
        'AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA',
        'TTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTT'
    ]
    
    print(f"📊 Testing with {len(test_sequences)} sequences...")
    
    # Run analysis
    results = pipeline.analyze_sequences(test_sequences)
    
    print("\n📈 Results Summary:")
    print(f"  • Total sequences: {results['summary']['total_sequences']}")
    print(f"  • Clusters found: {results['cluster_info']['n_clusters']}")
    print(f"  • Noise points: {results['cluster_info']['n_noise']}")
    print(f"  • Novel sequences: {results['summary']['n_novel_sequences']}")
    print(f"  • Species detected: {results['summary']['species_detected']}")
    
    # Show cluster assignments
    print("\n🎯 Cluster Assignments:")
    for i, seq_result in enumerate(results['sequence_results']):
        short_seq = seq_result['sequence_id']
        print(f"  {short_seq}: {seq_result['common_name']} → Cluster {seq_result['cluster_id']} (confidence: {seq_result['confidence']:.2f})")
    
    print("\n✅ ML Pipeline test completed successfully!")
    return results

if __name__ == "__main__":
    test_pipeline()
