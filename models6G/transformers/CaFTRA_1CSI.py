import torch
import torch.nn as nn
import math

from .modules.encoder import EncoderBlock
from .modules.decoder import DecoderBlockCaFTRA
from .modules.encoding import FeatureIndexEncoding

# This contains the baseline model for the study - CaFTRA architecture #
# CaFTRA has an Encoder-Decoder architecture #
# Compare against Encoder-Stack architecture only, which performs best #

# -> CaFTRA : Transformer, encoder-decoder w/o. positional encoding
# -> TE : Transformer, encoder-stack w. positinal encoding

# Encoder + Decoder w. Learnable Query Embeddings


class CaFTRA(nn.Module):
    def __init__(
            self,
            input_dim : int = 1,
            embed_dim : int = 256,
            num_embed : int = 13,
            num_heads : int = 4,  # 256 / 4 = 64 -> sqrt(64) = 8
            num_query : int = 1,
            prediction_head_dims : list[int] = [4,16,16,24,5],  # per prediction head
            num_encoder_blocks : int = 1,
            num_decoder_blocks : int = 2,
            dropout : float = 0.2,
            ):
        super().__init__()
        
        self.input_proj = nn.Linear(input_dim, embed_dim)
        nn.init.xavier_uniform_(self.input_proj.weight)
        self.feature_encoding = FeatureIndexEncoding(num_embed, embed_dim)
        self.encoder_stack = nn.ModuleList([
            EncoderBlock(embed_dim, num_heads, 2*embed_dim, dropout)
            for _ in range(num_encoder_blocks)
        ])
        self.query_embed = nn.Parameter(torch.randn(num_query, embed_dim) * 0.02)
        self.decoder_stack = nn.ModuleList([
            DecoderBlockCaFTRA(embed_dim, num_heads, 2*embed_dim, dropout)
            for _ in range(num_decoder_blocks)
        ])
        self.prediction_heads = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(embed_dim),
                nn.Linear(embed_dim, embed_dim),
                nn.GELU(),
                nn.Dropout(p=dropout),
                nn.Linear(embed_dim, embed_dim//2),
                nn.GELU(),
                nn.Linear(embed_dim//2, embed_dim//4),
                nn.GELU(),
                nn.Linear(embed_dim//4, head_dim)
            )
         for head_dim in prediction_head_dims])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]
        # linear embedding & feature index encoding
        # inp embeds : [B, T, 1] -> [B, T, D]
        # feat codes : [1, T, D] -> [B, T, D]
        x = self.input_proj(x) + self.feature_encoding(batch_size)

        # encoder stack
        for encoder_block in self.encoder_stack:
            x = encoder_block(x)
        memory = x

        # decoder stack
        q = self.query_embed.unsqueeze(0).expand(batch_size, -1, -1)
        for decoder_block in self.decoder_stack:
            q = decoder_block(q, memory)

        # prediction heads
        head_logits = [head(q) for head in self.prediction_heads]
        return head_logits
        

def main():
    batch_size = 32
    num_embed = 13  # xbs,ybs,zbs,xue,yue,zue,rbi,plvl,ri,cqi1,cqi2,pmii11,pmii13
    input_dim = 1
    embed_dim = 256
    t = torch.randn(batch_size, num_embed, input_dim)
    caftra = CaFTRA(
        input_dim=input_dim,
        embed_dim=embed_dim,
        num_embed=num_embed,
        num_heads=4,
        num_query=1,
        prediction_head_dims=[4,16,16,24,5],
        num_encoder_blocks=1,
        num_decoder_blocks=2,
        dropout=0.2
    )
    parameter_count = sum(p.numel() for p in caftra.parameters() if p.requires_grad)
    print(f"Number of trainable parameters: {parameter_count}")

    out: list[torch.Tensor] = caftra(t)
    print(out[0].shape)



if __name__=="__main__":
    main()
