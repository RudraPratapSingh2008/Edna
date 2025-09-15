#!/usr/bin/env python3
"""
Quick installation test for eDNA pipeline.
Run this script to verify that all dependencies are properly installed.
"""

import sys
import importlib

def test_import(module_name, description=""):
    """Test importing a module and print result."""
    try:
        importlib.import_module(module_name)
        print(f"✅ {module_name} {description}")
        return True
    except ImportError as e:
        print(f"❌ {module_name} {description} - {e}")
        return False

def main():
    """Run installation tests."""
    print("🔬 Testing eDNA Pipeline Installation\n")
    
    # Core scientific packages
    success = True
    success &= test_import("numpy", "- Numerical computing")
    success &= test_import("pandas", "- Data manipulation")
    success &= test_import("scipy", "- Scientific computing")
    success &= test_import("sklearn", "- Machine learning")
    
    # Specialized packages
    success &= test_import("umap", "- Dimensionality reduction")
    success &= test_import("hdbscan", "- Clustering")
    success &= test_import("faiss", "- Similarity search")
    success &= test_import("torch", "- Deep learning")
    
    # Bioinformatics
    success &= test_import("Bio", "- Bioinformatics (BioPython)")
    success &= test_import("pyfastx", "- Fast FASTA/FASTQ parsing")
    
    # Visualization
    success &= test_import("matplotlib", "- Plotting")
    success &= test_import("plotly", "- Interactive plots")
    success &= test_import("seaborn", "- Statistical visualization")
    
    # Network analysis
    success &= test_import("networkx", "- Graph analysis")
    
    # Utilities
    success &= test_import("yaml", "- Configuration")
    success &= test_import("tqdm", "- Progress bars")
    success &= test_import("loguru", "- Logging")
    
    # Workflow management
    success &= test_import("snakemake", "- Workflow management")
    
    # Our package
    print("\n📦 Testing eDNA AI Package:")
    success &= test_import("edna_ai", "- Main package")
    
    if success:
        try:
            import edna_ai
            print(f"✅ Package version: {edna_ai.__version__}")
            print(f"✅ Package author: {edna_ai.__author__}")
            
            # Test importing all modules
            from edna_ai import (io, utils, kmers, embeddings, cluster, 
                               novelty, taxonomy, abundance, diversity, 
                               ecology, phylo, reporting)
            print("✅ All edna_ai modules imported successfully")
            
        except Exception as e:
            print(f"❌ Error testing edna_ai package: {e}")
            success = False
    
    print("\n" + "="*50)
    if success:
        print("🎉 All tests passed! Installation is successful.")
        print("You can now run the eDNA pipeline.")
    else:
        print("⚠️  Some tests failed. Please check the installation.")
        sys.exit(1)

if __name__ == "__main__":
    main()
