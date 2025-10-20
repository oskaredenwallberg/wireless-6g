import torch
import torch.nn as nn

from transformer_modules.encoding import FeatureIndexEncoding
from transformer_modules.attention import MultiHeadSelfAttention

class EncoderBlock(nn.Module):
    def __init__(
            self,
            embed_dim : int,
            num_heads : int,
            ffn_dim : int,  # x2 normally
            dropout : float,
            ):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mhsa = MultiHeadSelfAttention(embed_dim, num_heads, dropout)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.mhsa(self.norm1(x))  # pre-norm
        x = x + self.ffn(self.norm2(x))
        return x


class TransformerEncoderCSI1(nn.Module):
    def __init__(
            self,
            input_dim : int,
            embed_dim : int,
            num_embed : int,
            num_heads : int,
            head_dims : list[int],
            num_block : int,
            dropout : float,
            ):
        super().__init__()
        self.num_embed = num_embed
        self.input_dim = input_dim

        # input embeddings
        self.input_proj = nn.Linear(input_dim, embed_dim)
        nn.init.xavier_uniform_(self.input_proj.weight)

        # feature index encoding
        self.feature_encoding = FeatureIndexEncoding(num_embed, embed_dim)

        # encoder stack
        self.encoder_stack = nn.ModuleList(
            EncoderBlock(embed_dim, num_heads, 2*embed_dim, dropout)
            for _ in range(num_block)
        )

        # layer norm
        self.norm = nn.LayerNorm(embed_dim)

        # MLP stem
        self.mlp_stem = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(embed_dim, embed_dim//2),
            nn.GELU(),
            nn.Linear(embed_dim//2, embed_dim//4),
            nn.GELU(),
        )

        # prediction heads
        self.output_heads = nn.ModuleList(
            nn.Linear(embed_dim//4, head_dim)
            for head_dim in head_dims
        )

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        batch_size, num_embed, _ = x.shape
        assert num_embed == self.num_embed, "Number of embeddings has to match input sequence length."
        # x = x.unsqueeze(-1)  # NOTE already added in to_dataloader function
        # assert input_dim == self.input_dim, "Specified input dimension has to match x input dimension."
        # linear embedding & feature index encoding
        # inp embeds : [B, T, 1] -> [B, T, D]
        # feat codes : [1, T, D] -> [B, T, D]
        x = self.input_proj(x) + self.feature_encoding(batch_size)

        # encoder stack
        for encoder_block in self.encoder_stack:
            x = encoder_block(x)
        memory = x

        # norm & pool, shared MLP stem
        memory = torch.mean(self.norm(memory), dim=1)  # [B, T, D] -> [B, D]
        memory = self.mlp_stem(memory)  # [B, D] -> [B, D/4]

        # prediction heads
        return torch.concat([head(memory) for head in self.output_heads], dim=1)  # [B, D/4] -> [B, C_i]
