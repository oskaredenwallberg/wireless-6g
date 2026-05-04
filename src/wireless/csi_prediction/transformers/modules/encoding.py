import torch
import torch.nn as nn


class CSIEncoder(nn.Module):
    def __init__(
            self,
            embed_dim : int,
            w_i11 : bool,
            ):
        super().__init__()
        field_dims = [4,16,16,24,5] if w_i11 else [4,16,16,5]
        field_embs = [4,8,8,8,4]    if w_i11 else [8,8,8,8]
        self.proj_dim = sum(field_embs)
        self.embeds = nn.ModuleList(
            nn.Embedding(field_dims[i], field_embs[i])
            for i in range(len(field_dims))
        )
        self.embed_proj = nn.Linear(self.proj_dim, embed_dim)

    def forward(self, csi: torch.Tensor) -> torch.Tensor:
        fields = csi.split(1, dim=-1)
        latent = torch.cat([
            embedding(fields[i].squeeze(-1).long())
            for i, embedding in enumerate(self.embeds)
        ], dim=-1)
        assert latent.size(-1) == self.proj_dim, latent.shape
        return self.embed_proj(latent)


class ConditionEncoder(nn.Module):
    def __init__(
            self,
            embed_dim : int,
            n_components: int,
            # dropout : float = 0.0,  # NOTE add later on
            ):
        super().__init__()
        self.embed_dim = embed_dim
        # self.dropout = dropout

        self.pl_embedding = nn.Embedding(10, 8)
        self.rb_embedding = nn.Embedding(100, 8)

        proj_dim = 16
        self.linear_pl = nn.Linear(8, proj_dim)
        self.linear_rb = nn.Linear(8, proj_dim)
        self.linear_c = nn.Linear(n_components-2, proj_dim)

        self.silu = nn.SiLU()
        self.norm = nn.LayerNorm(3*proj_dim)
        self.linear_out = nn.Linear(3*proj_dim, embed_dim)

    def forward(
            self,
            cond : torch.Tensor,
        ) -> torch.Tensor:
        assert cond.ndim == 3, cond.ndim
        pl, rb, components = cond.split([1, 1, cond.size(-1)-2], dim=-1)
        assert pl.shape == cond.shape[:-1]+(1,), pl.shape
        assert ((0 < pl) & (pl < 11)).all(), (pl.min(), pl.max())

        pl_emb: torch.Tensor = self.pl_embedding(pl.squeeze(-1).long() - 1)  # shift to 0..9 from 1..10
        rb_emb: torch.Tensor = self.rb_embedding(rb.squeeze(-1).long())
        pl_emb = self.linear_pl(pl_emb)
        rb_emb = self.linear_rb(rb_emb)
        comps_emb = self.linear_c(components)

        c = torch.cat([pl_emb, rb_emb, comps_emb], dim=-1)
        c = self.silu(c)
        c = self.norm(c)
        c_emb: torch.Tensor = self.linear_out(c)
        
        return c_emb

class RotaryPositionalEmbedding(nn.Module):
    def __init__(
            self,
            base = 10_000,
        ):
        super().__init__()
        self.base = base

    def rotate_half(self, x: torch.Tensor) -> torch.Tensor:
        x1 = x[..., 0::2]  # even
        x2 = x[..., 1::2]  # odd
        return torch.stack([-x2, x1], dim=3).reshape_as(x)

    def forward(self, q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        _, _, n_tokens, d_k = q.shape
        assert d_k % 2 == 0, d_k
        device, dtype = q.device, q.dtype

        freq = 1 / (self.base ** torch.arange(0, d_k, 2, device=device, dtype=dtype) / d_k)
        pos = torch.arange(n_tokens, device=device, dtype=dtype)
        theta = pos[..., None] * freq[None, None, ...]
        cos = theta.cos()
        sin = theta.sin()
        cos = torch.stack([cos, cos], dim=-1).reshape(1, 1, n_tokens, d_k)
        sin = torch.stack([sin, sin], dim=-1).reshape(1, 1, n_tokens, d_k)

        q = q * cos + self.rotate_half(q) * sin
        k = k * cos + self.rotate_half(k) * sin

        return q, k
        




# class LearnablePositionalEncoding(nn.Module):
#     def __init__(
#             self,
#             num_tokens : int,  # num RB
#             embed_dim : int,  # experiment with 64, ..., 256, 512, 1024
#         ):
#         super().__init__()
#         self.pe = nn.Embedding(num_tokens, embed_dim)

#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         B, T, _ = x.shape
#         positions = torch.arange(0, T).expand(B, T)
#         return self.pe(positions)
    

# class SinusodalPositionalEncoding(nn.Module):
#     def __init__(
#             self,
#             embed_dim : int,  # 128
#             ):
#         super().__init__()
#         # Sinusodal encoding table
#         self.power_max = 100
#         position = torch.arange(self.power_max+1).unsqueeze(1)  # [101, 1]
#         scale_factor = torch.div(1, torch.pow(10000, torch.arange(0, embed_dim, 2)/embed_dim))  # [64]
#         self.table = torch.zeros((self.power_max+1, embed_dim))  # [101, 128]
#         self.table[:, 0::2] = torch.sin(position * scale_factor)
#         self.table[:, 1::2] = torch.cos(position * scale_factor)
    
#     def forward(self, power: int) -> torch.Tensor:
#         assert power < self.power_max, f"Power must be less than {self.power_max}"  # 0-100 (101)
#         return self.table[power]


# class FeatureIndexEncoding(nn.Module):
#     def __init__(
#             self,
#             num_embed : int,
#             embed_dim : int,
#             ):
#         super().__init__()
#         self.num_embed = num_embed
#         self.feature_codes = nn.Parameter(torch.randn(num_embed, embed_dim, dtype=torch.float32) * 0.02)
    
#     def forward(self, batch_size: int) -> torch.Tensor:
#         return self.feature_codes.unsqueeze(0).expand(batch_size, -1, -1)

