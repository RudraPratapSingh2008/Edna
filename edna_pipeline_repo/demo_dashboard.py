#!/usr/bin/env python3
"""
eDNA Dashboard Demo
Creates sample FASTQ files and demonstrates the dashboard functionality
"""

import os
from pathlib import Path
import tempfile

def create_sample_fastq_files():
    """Create sample FASTQ files for dashboard demonstration"""
    
    # Sample sequences (environmental DNA-like sequences)
    sample_sequences = [
        # Sample 1: Marine environment
        {
            "name": "marine_sample.fastq",
            "sequences": [
                ("@seq1_marine_bacteria_1", "ATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCG", "+", "IIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIII"),
                ("@seq2_marine_algae_1", "GCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTA", "+", "HHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHH"),
                ("@seq3_marine_fish_1", "AATTGGCCAATTGGCCAATTGGCCAATTGGCCAATTGGCCAATTGGCC", "+", "JJJJJJJJJJJJJJJJJJJJJJJJJJJJJJJJJJJJJJJJJJJJJJJJ"),
                ("@seq4_marine_bacteria_2", "TTAACCGGTTAACCGGTTAACCGGTTAACCGGTTAACCGGTTAACCGG", "+", "IIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIII"),
                ("@seq5_marine_plankton_1", "CCGGAATTCCGGAATTCCGGAATTCCGGAATTCCGGAATTCCGGAATT", "+", "HHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHH"),
            ]
        },
        # Sample 2: Freshwater environment
        {
            "name": "freshwater_sample.fastq", 
            "sequences": [
                ("@seq1_freshwater_bacteria_1", "AGCTCTCGAGCTCTCGAGCTCTCGAGCTCTCGAGCTCTCGAGCTCTCG", "+", "JJJJJJJJJJJJJJJJJJJJJJJJJJJJJJJJJJJJJJJJJJJJJJJ"),
                ("@seq2_freshwater_algae_1", "TGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCA", "+", "IIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIII"),
                ("@seq3_freshwater_fish_1", "ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT", "+", "HHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHH"),
                ("@seq4_freshwater_bacteria_2", "CGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGAT", "+", "JJJJJJJJJJJJJJJJJJJJJJJJJJJJJJJJJJJJJJJJJJJJJJJ"),
                ("@seq5_freshwater_invertebrate_1", "GTCAGTCAGTCAGTCAGTCAGTCAGTCAGTCAGTCAGTCAGTCAGTCA", "+", "IIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIII"),
                ("@seq6_freshwater_plant_1", "TACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACG", "+", "HHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHH"),
            ]
        }
    ]
    
    # Create sample files directory
    samples_dir = Path("sample_data")
    samples_dir.mkdir(exist_ok=True)
    
    # Write sample FASTQ files
    for sample in sample_sequences:
        filepath = samples_dir / sample["name"]
        with open(filepath, 'w') as f:
            for seq_id, sequence, plus, quality in sample["sequences"]:
                f.write(f"{seq_id}\n{sequence}\n{plus}\n{quality}\n")
        
        print(f"✅ Created sample file: {filepath}")
    
    return samples_dir

def print_dashboard_instructions():
    """Print instructions for using the dashboard"""
    
    print("\n" + "="*60)
    print("🧬 eDNA AI PIPELINE DASHBOARD DEMO")
    print("="*60)
    
    print("\n📋 DASHBOARD FEATURES:")
    print("• 🏠 Home: Overview and pipeline status")
    print("• 📤 Upload & Analyze: Upload FASTQ files for analysis")
    print("• 📊 View Results: Interactive charts and data tables")
    print("• 📈 Analytics: Advanced metrics and recommendations")
    
    print("\n🚀 HOW TO USE:")
    print("1. Navigate to the 'Upload & Analyze' page")
    print("2. Upload the sample FASTQ files created in the 'sample_data' folder")
    print("3. Click 'Start Analysis' to run the eDNA pipeline")
    print("4. Watch real-time progress as the pipeline processes your data")
    print("5. View results with interactive visualizations")
    print("6. Download results as CSV/JSON files")
    
    print("\n📁 SAMPLE FILES CREATED:")
    sample_files = list(Path("sample_data").glob("*.fastq"))
    for file in sample_files:
        print(f"   • {file.name}")
    
    print("\n🌐 DASHBOARD ACCESS:")
    print("   URL: http://localhost:8501")
    print("   Status: Dashboard should be running in your browser")
    
    print("\n💡 FEATURES TO TRY:")
    print("• Upload multiple FASTQ files at once")
    print("• Adjust analysis parameters (quality thresholds, k-mer size)")
    print("• View real-time progress during analysis")
    print("• Explore interactive charts and visualizations")
    print("• Download results for external analysis")
    print("• Check quality metrics and get recommendations")
    
    print("\n🔬 EXPECTED RESULTS:")
    print("• Species detection from marine and freshwater environments")
    print("• Taxonomic classification of bacteria, algae, fish, etc.")
    print("• Abundance calculations showing relative species distribution")
    print("• Diversity metrics and quality assessments")
    
    print("\n" + "="*60)
    print("🎉 Dashboard is ready! Start uploading files to see the magic!")
    print("="*60 + "\n")

def main():
    """Main demo function"""
    
    print("🧬 Setting up eDNA Dashboard Demo...")
    
    # Create sample FASTQ files
    samples_dir = create_sample_fastq_files()
    
    # Print instructions
    print_dashboard_instructions()
    
    print("✅ Demo setup complete!")
    print(f"📁 Sample files location: {samples_dir.absolute()}")
    print("🌐 Dashboard URL: http://localhost:8501")

if __name__ == "__main__":
    main()
