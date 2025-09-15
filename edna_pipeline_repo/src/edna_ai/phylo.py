"""Phylogenetic analysis for eDNA sequences."""

from typing import List, Tuple, Optional, Dict
import numpy as np
import pandas as pd
from Bio import Phylo
from Bio.Phylo import TreeConstruction
from Bio.Align import PairwiseAligner
from io import StringIO

def calculate_distance_matrix(sequences: List[Tuple[str, str]]) -> np.ndarray:
    """Calculate pairwise distance matrix for sequences."""
    n_seqs = len(sequences)
    distances = np.zeros((n_seqs, n_seqs))
    
    aligner = PairwiseAligner()
    aligner.mode = 'global'
    aligner.match_score = 2
    aligner.mismatch_score = -1
    aligner.open_gap_score = -2
    aligner.extend_gap_score = -0.5
    
    for i in range(n_seqs):
        for j in range(i + 1, n_seqs):
            seq1 = sequences[i][1]
            seq2 = sequences[j][1]
            
            # Simple distance based on alignment score
            try:
                alignment = aligner.align(seq1, seq2)
                score = alignment.score if alignment else 0
                max_score = max(len(seq1), len(seq2)) * aligner.match_score
                
                # Convert to distance (0 = identical, 1 = completely different)
                distance = 1.0 - (score / max_score) if max_score > 0 else 1.0
                distance = max(0.0, min(1.0, distance))  # Clamp to [0, 1]
                
                distances[i, j] = distance
                distances[j, i] = distance
            except Exception:
                # Fallback: simple hamming-like distance
                min_len = min(len(seq1), len(seq2))
                if min_len > 0:
                    matches = sum(c1 == c2 for c1, c2 in zip(seq1[:min_len], seq2[:min_len]))
                    distance = 1.0 - (matches / min_len)
                else:
                    distance = 1.0
                
                distances[i, j] = distance
                distances[j, i] = distance
    
    return distances

def build_nj_tree(sequences: List[Tuple[str, str]]) -> str:
    """Build neighbor-joining tree from sequences."""
    if len(sequences) < 2:
        return "();"
    
    try:
        # Calculate distance matrix
        distances = calculate_distance_matrix(sequences)
        
        # Create distance matrix object
        seq_names = [seq_id for seq_id, _ in sequences]
        dm = TreeConstruction.DistanceMatrix(names=seq_names)
        
        # Fill distance matrix
        for i in range(len(sequences)):
            row = [distances[i, j] for j in range(i + 1)]
            dm.matrix.append(row)
        
        # Build tree
        constructor = TreeConstruction.DistanceTreeConstructor()
        tree = constructor.nj(dm)
        
        # Convert to Newick string
        output = StringIO()
        Phylo.write(tree, output, "newick")
        return output.getvalue().strip()
    
    except Exception as e:
        print(f"Warning: Tree construction failed: {e}")
        # Return placeholder tree
        if len(sequences) == 2:
            return f"({sequences[0][0]}:0.1,{sequences[1][0]}:0.1);"
        else:
            # Create simple star tree
            leaves = [f"{seq_id}:0.1" for seq_id, _ in sequences[:min(10, len(sequences))]]
            return f"({','.join(leaves)});"

def build_placeholder_tree(sequences: List[Tuple[str, str]]) -> str:
    """Build a simple placeholder tree."""
    if len(sequences) == 0:
        return "();"
    elif len(sequences) == 1:
        return f"({sequences[0][0]}:0.1);"
    elif len(sequences) == 2:
        return f"({sequences[0][0]}:0.1,{sequences[1][0]}:0.1);"
    elif len(sequences) == 3:
        return f"({sequences[0][0]}:0.1,{sequences[1][0]}:0.1,{sequences[2][0]}:0.1);"
    else:
        # Create nested tree structure
        return f"({sequences[0][0]}:0.1,{sequences[1][0]}:0.1,({sequences[2][0]}:0.05,{sequences[3][0]}:0.05):0.05);"
