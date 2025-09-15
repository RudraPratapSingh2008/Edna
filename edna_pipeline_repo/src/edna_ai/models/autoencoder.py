"""Autoencoder models for sequence representation learning."""

from __future__ import annotations
from typing import List, Tuple
import torch
from torch import nn

class AE(nn.Module):
    """Autoencoder for sequence embeddings."""
    
    def __init__(
        self,
        in_dim: int,
        hidden: List[int] = [256, 128],
        latent_dim: int = 64,
        dropout: float = 0.1
    ):
        super().__init__()
        
        # Encoder
        encoder_layers = []
        prev_dim = in_dim
        
        for h_dim in hidden:
            encoder_layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_dim = h_dim
        
        encoder_layers.append(nn.Linear(prev_dim, latent_dim))
        self.encoder = nn.Sequential(*encoder_layers)
        
        # Decoder
        decoder_layers = []
        prev_dim = latent_dim
        
        for h_dim in reversed(hidden):
            decoder_layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_dim = h_dim
        
        decoder_layers.extend([
            nn.Linear(prev_dim, in_dim),
            nn.ReLU()  # Ensure non-negative outputs for k-mer frequencies
        ])
        self.decoder = nn.Sequential(*decoder_layers)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass through autoencoder."""
        z = self.encoder(x)
        x_hat = self.decoder(z)
        return x_hat, z

class VAE(nn.Module):
    """Variational Autoencoder for sequence embeddings."""
    
    def __init__(
        self,
        in_dim: int,
        hidden: List[int] = [256, 128],
        latent_dim: int = 64,
        dropout: float = 0.1
    ):
        super().__init__()
        
        # Encoder
        encoder_layers = []
        prev_dim = in_dim
        
        for h_dim in hidden:
            encoder_layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_dim = h_dim
        
        self.encoder_base = nn.Sequential(*encoder_layers)
        
        # Latent space parameters
        self.mu_layer = nn.Linear(prev_dim, latent_dim)
        self.logvar_layer = nn.Linear(prev_dim, latent_dim)
        
        # Decoder
        decoder_layers = []
        prev_dim = latent_dim
        
        for h_dim in reversed(hidden):
            decoder_layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_dim = h_dim
        
        decoder_layers.extend([
            nn.Linear(prev_dim, in_dim),
            nn.ReLU()
        ])
        self.decoder = nn.Sequential(*decoder_layers)
    
    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Reparameterization trick."""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass through VAE."""
        h = self.encoder_base(x)
        mu = self.mu_layer(h)
        logvar = self.logvar_layer(h)
        
        z = self.reparameterize(mu, logvar)
        x_hat = self.decoder(z)
        
        return x_hat, z, mu, logvar
