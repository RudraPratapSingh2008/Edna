"""Models package for eDNA analysis."""

from .autoencoder import AE, VAE
from .contrastive import ContrastiveEncoder

__all__ = ["AE", "VAE", "ContrastiveEncoder"]
