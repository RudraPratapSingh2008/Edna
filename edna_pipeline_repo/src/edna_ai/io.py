"""Input/output utilities for eDNA pipeline."""

from pathlib import Path
from typing import List, Tuple, Optional
import pandas as pd
from Bio import SeqIO

def read_fasta(path: str | Path) -> List[Tuple[str, str]]:
    """Read FASTA file and return list of (id, sequence) tuples."""
    sequences: List[Tuple[str, str]] = []
    
    try:
        for record in SeqIO.parse(path, "fasta"):
            sequences.append((record.id, str(record.seq)))
    except Exception:
        # Fallback manual parser
        sequences = []
        name: Optional[str] = None
        buf: List[str] = []
        
        with open(path) as fh:
            for line in fh:
                line = line.strip()
                if line.startswith(">"):
                    if name is not None:
                        sequences.append((name, "".join(buf)))
                    name = line[1:]
                    buf = []
                elif line:
                    buf.append(line)
        
        if name is not None:
            sequences.append((name, "".join(buf)))
    
    return sequences

def write_csv(df: pd.DataFrame, path: str | Path) -> None:
    """Write DataFrame to CSV, creating directories as needed."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)

def read_fastq(path: str | Path) -> List[Tuple[str, str, str]]:
    """Read FASTQ file and return list of (id, sequence, quality) tuples."""
    records: List[Tuple[str, str, str]] = []
    
    with open(path) as fh:
        while True:
            header = fh.readline().strip()
            if not header:
                break
            seq = fh.readline().strip()
            plus = fh.readline().strip()
            qual = fh.readline().strip()
            
            if header.startswith("@"):
                records.append((header[1:], seq, qual))
    
    return records
