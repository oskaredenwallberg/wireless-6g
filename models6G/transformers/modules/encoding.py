import torch
import torch.nn as nn


class LearnablePositionalEncoding(nn.Module):
    def __init__(
            self,
            num_tokens : int,  # num RB
            embed_dim : int,  # experiment with 64, ..., 256, 512, 1024
        ):
        super().__init__()
        self.pe = nn.Embedding(num_tokens, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        positions = torch.arange(0, T).expand(B, T)
        return self.pe(positions)
    

class SinusodalPositionalEncoding(nn.Module):
    def __init__(
            self,
            embed_dim : int,  # 128
            ):
        super().__init__()
        # Sinusodal encoding table
        self.power_max = 100
        position = torch.arange(self.power_max+1).unsqueeze(1)  # [101, 1]
        scale_factor = torch.div(1, torch.pow(10000, torch.arange(0, embed_dim, 2)/embed_dim))  # [64]
        self.table = torch.zeros((self.power_max+1, embed_dim))  # [101, 128]
        self.table[:, 0::2] = torch.sin(position * scale_factor)
        self.table[:, 1::2] = torch.cos(position * scale_factor)
    
    def forward(self, power: int) -> torch.Tensor:
        assert power < self.power_max, f"Power must be less than {self.power_max}"  # 0-100 (101)
        return self.table[power]


class FeatureIndexEncoding(nn.Module):
    def __init__(
            self,
            num_embed : int,
            embed_dim : int,
            ):
        super().__init__()
        self.num_embed = num_embed
        self.feature_codes = nn.Parameter(torch.randn(num_embed, embed_dim, dtype=torch.float32) * 0.02)
    
    def forward(self, batch_size: int) -> torch.Tensor:
        return self.feature_codes.unsqueeze(0).expand(batch_size, -1, -1)



