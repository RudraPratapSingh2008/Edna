"""Contrastive learning models for sequence representation."""

from __future__ import annotations
from typing import List, Tuple
import torch
from torch import nn
import torch.nn.functional as F

class ContrastiveEncoder(nn.Module):
    """Contrastive encoder for self-supervised learning."""
    
    def __init__(
        self,
        in_dim: int,
        hidden: List[int] = [256, 128],
        out_dim: int = 64,
        dropout: float = 0.1,
        temperature: float = 0.1
    ):
        super().__init__()
        
        self.temperature = temperature
        
        # Encoder network
        layers = []
        prev_dim = in_dim
        
        for h_dim in hidden:
            layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_dim = h_dim
        
        layers.append(nn.Linear(prev_dim, out_dim))
        self.encoder = nn.Sequential(*layers)
        
        # Projection head for contrastive learning
        self.projection = nn.Sequential(
            nn.Linear(out_dim, out_dim),
            nn.ReLU(),
            nn.Linear(out_dim, out_dim // 2)
        )
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass."""
        features = self.encoder(x)
        projections = self.projection(features)
        return features, projections
    
    def contrastive_loss(
        self,
        projections1: torch.Tensor,
        projections2: torch.Tensor
    ) -> torch.Tensor:
        """Compute contrastive loss between two augmented views."""
        # Normalize projections
        projections1 = F.normalize(projections1, dim=1)
        projections2 = F.normalize(projections2, dim=1)
        
        batch_size = projections1.shape[0]
        
        # Compute similarity matrix
        logits_aa = torch.matmul(projections1, projections1.T) / self.temperature
        logits_bb = torch.matmul(projections2, projections2.T) / self.temperature
        logits_ab = torch.matmul(projections1, projections2.T) / self.temperature
        logits_ba = torch.matmul(projections2, projections1.T) / self.temperature
        
        # Remove self-similarities
        logits_aa = logits_aa - torch.eye(batch_size, device=logits_aa.device) * 1e9
        logits_bb = logits_bb - torch.eye(batch_size, device=logits_bb.device) * 1e9
        
        # Positive pairs are on the diagonal of logits_ab and logits_ba
        labels = torch.arange(batch_size, device=projections1.device)
        
        # Loss for first augmentation
        loss_a = F.cross_entropy(
            torch.cat([logits_ab, logits_aa], dim=1),
            labels
        )
        
        # Loss for second augmentation
        loss_b = F.cross_entropy(
            torch.cat([logits_ba, logits_bb], dim=1),
            labels
        )
        
        return (loss_a + loss_b) / 2

def create_augmented_pairs(X: torch.Tensor, noise_std: float = 0.1) -> Tuple[torch.Tensor, torch.Tensor]:
    """Create augmented pairs for contrastive learning."""
    # For k-mer vectors, we can add small amounts of noise as augmentation
    # In practice, you might use more sophisticated augmentations
    
    X1 = X + torch.randn_like(X) * noise_std
    X2 = X + torch.randn_like(X) * noise_std
    
    # Ensure non-negative values (for k-mer frequencies)
    X1 = torch.clamp(X1, min=0)
    X2 = torch.clamp(X2, min=0)
    
    return X1, X2
