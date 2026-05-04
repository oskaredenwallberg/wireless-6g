import torch
import torch.nn as nn

from .attention import MultiHeadCrossAttention

# DECODER BLOCK #

class DecoderBlockCaFTRA(nn.Module):
    def __init__(
            self,
            embed_dim : int,
            num_heads : int,
            ffn_dim : int,  # 2x normally
            dropout : float,
            ):
        super().__init__()
        self.norm_q1 = nn.LayerNorm(embed_dim)
        self.norm_kv = nn.LayerNorm(embed_dim)
        self.norm_q2 = nn.LayerNorm(embed_dim)
        self.mhca = MultiHeadCrossAttention(embed_dim, num_heads, dropout)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(ffn_dim, embed_dim),
            nn.Dropout(p=dropout),
        )
    
    def forward(self, q: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        q = q + self.mhca(self.norm_q1(q), self.norm_kv(memory))  # pre-norm
        q = q + self.ffn(self.norm_q2(q))
        return q


