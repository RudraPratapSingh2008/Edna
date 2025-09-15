#!/usr/bin/env python3
"""Build phylogenetic backbone tree for eDNA sequences."""

from Bio import Phylo
from pathlib import Path
import argparse

def build_tree(input_fasta: str, output_tree: str):
    """Build a simple NJ tree from sequences."""
    # Placeholder implementation
    # In production, this would use FastTree, RAxML, or similar
    tree_string = "(asv1:0.1,asv2:0.1,(asv3:0.05,asv4:0.05):0.05);"
    
    Path(output_tree).parent.mkdir(parents=True, exist_ok=True)
    with open(output_tree, 'w') as f:
        f.write(tree_string)
    
    print(f"Backbone tree saved to {output_tree}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    
    build_tree(args.input, args.output)
