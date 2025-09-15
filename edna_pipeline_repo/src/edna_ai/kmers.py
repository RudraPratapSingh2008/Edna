"""K-mer feature extraction for DNA sequences."""

from collections import Counter
from typing import Dict, List
import numpy as np
from itertools import product

ALPHABET = "ACGT"

def kmer_index(k: int) -> Dict[str, int]:
    """Create mapping from k-mers to indices."""
    kmers = [''.join(p) for p in product(ALPHABET, repeat=k)]
    return {kmer: i for i, kmer in enumerate(kmers)}

def kmer_vector(seq: str, k: int, index: Dict[str, int]) -> np.ndarray:
    """Convert sequence to k-mer frequency vector."""
    vec = np.zeros(len(index), dtype=np.float32)
    seq_upper = seq.upper()
    
    for i in range(len(seq_upper) - k + 1):
        kmer = seq_upper[i:i+k]
        if set(kmer) <= set(ALPHABET):  # Valid nucleotides only
            if kmer in index:
                vec[index[kmer]] += 1
    
    # Normalize to frequencies
    total = vec.sum()
    return vec / total if total > 0 else vec

def kmer_distance(v1: np.ndarray, v2: np.ndarray) -> float:
    """Compute cosine distance between k-mer vectors."""
    dot_product = np.dot(v1, v2)
    norms = np.linalg.norm(v1) * np.linalg.norm(v2)
    
    if norms == 0:
        return 1.0
    
    cosine_sim = dot_product / norms
    return 1.0 - cosine_sim

def extract_kmers(sequences: List[str], k: int = 6) -> np.ndarray:
    """Extract k-mer features for multiple sequences."""
    index = kmer_index(k)
    vectors = []
    
    for seq in sequences:
        vec = kmer_vector(seq, k, index)
        vectors.append(vec)
    
    return np.stack(vectors)
