"""Sequence embedding models for eDNA analysis."""

from __future__ import annotations
from typing import List, Optional, Dict
import numpy as np
import torch
from torch import nn
from .kmers import kmer_index, kmer_vector

class KmerEmbedder:
    """K-mer based sequence embedder."""
    
    def __init__(self, k: int = 6):
        self.k = k
        self.index = kmer_index(k)
        self.dim = len(self.index)
    
    def encode(self, sequences: List[str]) -> np.ndarray:
        """Encode sequences as k-mer frequency vectors."""
        vectors = []
        for seq in sequences:
            vec = kmer_vector(seq, self.k, self.index)
            vectors.append(vec)
        return np.stack(vectors)
    
    def get_dim(self) -> int:
        """Get embedding dimension."""
        return self.dim

class SequenceAutoencoder:
    """Autoencoder for learning sequence representations."""
    
    def __init__(
        self,
        input_dim: int,
        latent_dim: int = 64,
        hidden_dims: List[int] = [256, 128],
        dropout: float = 0.1
    ):
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.hidden_dims = hidden_dims
        self.dropout = dropout
        self.model: Optional[nn.Module] = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    def build_model(self) -> nn.Module:
        """Build autoencoder model."""
        from .models.autoencoder import AE
        model = AE(
            in_dim=self.input_dim,
            hidden=self.hidden_dims,
            latent_dim=self.latent_dim,
            dropout=self.dropout
        )
        return model.to(self.device)
    
    def fit(
        self,
        X: np.ndarray,
        epochs: int = 10,
        batch_size: int = 32,
        lr: float = 0.001,
        validation_split: float = 0.1
    ) -> Dict[str, List[float]]:
        """Train the autoencoder."""
        if self.model is None:
            self.model = self.build_model()
        
        # Convert to tensors
        X_tensor = torch.FloatTensor(X).to(self.device)
        
        # Split data
        n_val = int(len(X) * validation_split)
        indices = torch.randperm(len(X))
        
        X_train = X_tensor[indices[n_val:]]
        X_val = X_tensor[indices[:n_val]] if n_val > 0 else None
        
        # Training setup
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        criterion = nn.MSELoss()
        
        train_losses = []
        val_losses = []
        
        for epoch in range(epochs):
            # Training
            self.model.train()
            epoch_loss = 0.0
            n_batches = 0
            
            for i in range(0, len(X_train), batch_size):
                batch = X_train[i:i + batch_size]
                
                optimizer.zero_grad()
                recon, _ = self.model(batch)
                loss = criterion(recon, batch)
                loss.backward()
                optimizer.step()
                
                epoch_loss += loss.item()
                n_batches += 1
            
            train_losses.append(epoch_loss / n_batches)
            
            # Validation
            if X_val is not None:
                self.model.eval()
                with torch.no_grad():
                    val_recon, _ = self.model(X_val)
                    val_loss = criterion(val_recon, X_val)
                    val_losses.append(val_loss.item())
        
        return {"train_loss": train_losses, "val_loss": val_losses}
    
    def encode(self, X: np.ndarray) -> np.ndarray:
        """Encode sequences to latent representations."""
        if self.model is None:
            raise ValueError("Model not trained. Call fit() first.")
        
        self.model.eval()
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X).to(self.device)
            _, embeddings = self.model(X_tensor)
            return embeddings.cpu().numpy()
    
    def reconstruct(self, X: np.ndarray) -> np.ndarray:
        """Reconstruct sequences from input."""
        if self.model is None:
            raise ValueError("Model not trained. Call fit() first.")
        
        self.model.eval()
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X).to(self.device)
            reconstructed, _ = self.model(X_tensor)
            return reconstructed.cpu().numpy()
