import torch
import torch.nn as nn

from .encoding import ConditionEncoder, CSIEncoder
from .attention import MultiHeadSelfAttention

class EncoderBlock(nn.Module):
    def __init__(
            self,
            embed_dim : int,
            num_heads : int,
            ffn_dim : int,  # x2 normally
            dropout : float,
            ):
        super().__init__()
        # layer normalization
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)

        # FiLM layers
        self.film1 = nn.Linear(embed_dim, 2*embed_dim)
        self.film2 = nn.Linear(embed_dim, 2*embed_dim)
        nn.init.zeros_(self.film1.weight); nn.init.zeros_(self.film1.bias)
        nn.init.zeros_(self.film2.weight); nn.init.zeros_(self.film2.bias)

        # core layers
        self.mhsa = MultiHeadSelfAttention(embed_dim, num_heads, dropout)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, embed_dim),
            nn.Dropout(0.5*dropout),
        )
        # self.ffn_temp = nn.Sequential(  # HACK
        #     nn.Linear(embed_dim, ffn_dim),
        #     nn.GELU(),
        #     nn.Dropout(dropout),
        #     nn.Linear(ffn_dim, embed_dim),
        #     nn.Dropout(0.5*dropout),
        # )

    def forward(self, x: torch.Tensor, cond: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        # NOTE MHSA ablation
        x_ = x  # keep orig input for residual connection
        x = self.norm1(x)  # pre-norm
        gamma, Beta = torch.chunk(self.film1(cond), 2, dim=2)
        x = (1+gamma) * x + Beta  # +1 allows for unmodulated conditioning, identity mapping
        x = x_ + self.mhsa(x, mask)  # HACK

        # NOTE FiLM FNN version, line replaces self.mhsa
        # x = x_ + self.ffn_temp(x)  

        x_ = x  # keep orig input for residual connection
        x = self.norm2(x)
        gamma, Beta = torch.chunk(self.film2(cond), 2, dim=2)
        x = (1+gamma) * x + Beta
        x = x_ + self.ffn(x)
        return x


class TransformerEncoderCSI100(nn.Module):
    def __init__(
            self,
            embed_dim : int,
            w_i11 : bool,
            n_components : int,
            field_dims : list[int],
            n_attn_heads : int,
            n_blocks : int,
            dropout : float,
            ):
        super().__init__()
        self.csi_encoder = CSIEncoder(embed_dim, w_i11)
        self.condition_encoder = ConditionEncoder(embed_dim, n_components)

        # input projection
        self.input_proj = nn.Linear(2 * embed_dim, embed_dim)
        self.input_norm = nn.LayerNorm(embed_dim)
        nn.init.xavier_uniform_(self.input_proj.weight)

        # encoder stack
        self.encoder_stack = nn.ModuleList(
            EncoderBlock(embed_dim, n_attn_heads, 2*embed_dim, dropout)
            for _ in range(n_blocks)
        )

        # MLP stem
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim), nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(embed_dim, embed_dim//2), nn.GELU(),
        )

        # prediction heads
        self.field_heads = nn.ModuleList(
            nn.Sequential(
                nn.Linear(embed_dim//2, embed_dim//4), nn.GELU(),
                nn.Linear(embed_dim//4, f)
            ) for f in field_dims
        )

    def forward(
            self,
            csi: torch.Tensor, 
            cond: torch.Tensor,
        ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        # B, n_tokens, _,  = csi.shape  # [B, 100, 5]
        # assert sum(csi_splits) == csi.size(-1), (csi_splits, csi.size(-1))
        # assert sum(azi_splits) == azi.size(-1), (azi_splits, azi.size(-1))
        # assert sum(cond_splits) == cond.size(-1), (cond_splits, cond.size(-1))

        # input embeddings
        x_emb = self.csi_encoder(csi)  # [B, 100, D]
        c_emb = self.condition_encoder(cond)  # [B, 100, C]

        # mixing in conditions
        x = torch.cat([x_emb, c_emb], dim=-1)  # [B, 100, 3*D]
        x = self.input_proj(x)  # [B, 100, D]
        x = self.input_norm(x)

        # padding mask (virtual padding)
        # mask = torch.cat([
        #     torch.zeros((B, 1, 1, n_tokens)), 
        #     -torch.full((B, 1, 1, self.n_tokens-n_tokens), torch.inf)
        #     ], dim=3)
        
        # encoder stack
        for encoder_block in self.encoder_stack:
            x = encoder_block(x, c_emb, None)  # mask = None
        memory = x

        # shared MLP stem
        memory = self.ffn(memory)  # [B, D] -> [B, D/4]

        # prediction heads
        return [head(memory) for head in self.field_heads]  # [B, D/4] -> [B, C_i]


def new_model(device: torch.device) -> TransformerEncoderCSI100:
    # parameters used for all stored state dicts in results/
    embed_dim = 384
    w_i11 = True
    field_dims = [4,16,16,24,5] # if w_i11 else [4,16,16,5]
    n_attn_heads = 4
    n_blocks = 1
    dropout = 0.25
    n_components = 12

    te_csi100 = TransformerEncoderCSI100(
        embed_dim=embed_dim,
        w_i11=w_i11,
        n_components=n_components,
        field_dims=field_dims,
        n_attn_heads=n_attn_heads,
        n_blocks=n_blocks,
        dropout=dropout,
    ).to(device)

    return te_csi100


def load_model(path: str, device: torch.device) -> TransformerEncoderCSI100:
    model = new_model(device)
    state_dict = torch.load(path, map_location=device, weights_only=True)

    model.load_state_dict(state_dict)
    model.eval()
    
    return model



def main():
    batch_size = 1024
    embed_dim = 64
    n_tokens = 100
    n_fields = 5

    csi_src = torch.cat([
        torch.randint(0, 4,  size=(batch_size,1), dtype=torch.long),
        torch.randint(0, 16, size=(batch_size,1), dtype=torch.long),
        torch.randint(0, 16, size=(batch_size,1), dtype=torch.long),
        torch.randint(0, 24, size=(batch_size,1), dtype=torch.long),
        torch.randint(0, 5,  size=(batch_size,1), dtype=torch.long),
    ], dim=1).unsqueeze(1).expand(batch_size, n_tokens, n_fields)
    # print(csi_src.shape)
    
    # pl_tgt = torch.randint(low=1, high=10+1, size=(batch_size, 1), dtype=torch.long).unsqueeze(1).expand(batch_size, n_tokens, 1)
    # rb_idx = torch.randint(low=0, high=99+1, size=(batch_size, 1), dtype=torch.long).unsqueeze(1).expand(batch_size, n_tokens, 1)
    # bs_geo = torch.randint(low=-200, high=200, size=(batch_size, 3), dtype=torch.float32).unsqueeze(1).expand(batch_size, n_tokens, 3)
    # ue_geo = torch.randint(low=-200, high=200, size=(batch_size, 3), dtype=torch.float32).unsqueeze(1).expand(batch_size, n_tokens, 3)
    # conditions = [pl_tgt, rb_idx, bs_geo, ue_geo]
    # for c in conditions:
    #     print(c.shape)

    # # test condition encoder
    # condition_encoder = ConditionEncoder(embed_dim)
    # condition_emb = condition_encoder.forward(pl_tgt, bs_geo, ue_geo)
    # print(condition_emb.shape)

    # test csi encoder
    csi_encoder = CSIEncoder(embed_dim)
    csi_splits = [1,1,1,1,1]
    csi_emb = csi_encoder.forward(csi_src, csi_splits)
    print(csi_emb.shape)



    # te_csi1 = TransformerEncoderCSI100(
    #     embed_dim=embed_dim,
    #     field_dims=[4,16,16,24,5],
    #     n_attn_heads=8,
    #     n_blocks=3,
    #     dropout=0.2,
    # )
    # out = te_csi1.forward(csi_src, conditions)
    # print([o.shape for o in out])


if __name__=="__main__":
    main()








# TODO
# Drop RB_i from the input vector - the model does not understand order inherently.
#   Thus RB_i could instead be used for positional encoding. Organise input vectors
#   in order of RB_i and give learnable PE (also try sinusodal PE). Then the model
#   can itself learn the smooth relationship of CSI across the frequency domain. 
# Hybrid approach - provide RB_i both as PE and input feature. Does this improve performance?
#   With only RB_i as input the model has to learn itself the smoothness CSI w.r.t changes
#   in RB_i, it does not understand "distance or scale" inherently, RB_i is just a category. 

# Tomorrow - build TransformerEncoder, using positional encoding through the RB_i. And also
#   Train on one vs. a cluster of local RBs at once -> still only output for one CSI? 
#   Use zero padding at edges of RB (frequency domain). 
#   E.g. Predict csi for RB_27, also input ±3 RB_i:s. We need to check loss for all CSI
#   predictions, but perhaps we mainly care about the central one... (ask GPT bro about this)
#   ...Also compare performance to just predicting one at a time or all at once
# And reformat data - use all 100 RB_i but random P_level distr that add upp 100 W. 

# 500_000 random UE geolocations
# RB_i 1-100
# P_lvl normalized to sum to 100 across RBs, varying distributions (from even to spiky)



# Building a Multi Head Self Attension Transformer

# Transformer - Encoder-Decoder architecture as seen in paper

# Encoder -
# Encoder Block -  
# Input Embedding -> MHSA -> Residual Conn. & Norm -> 
#   FFN -> Residual Conn. & Norm -> Encoder Output

# Feed Forward Network (FFN) - 

# Multi Head Attention (MHA) - 
# Multi Head Self Attention (MHSA) - 
# Multi Head Cross Attention (MHCA) - 

# Positional Encoding (PE)
# Absolute Positional Encoding - Sinusodal Encodings, add to embeddings

# Residual Connection
# Skip layers
# Regularisation (Dropout)
# Layer Normalisation


# def scaled_dot_product_attention(Q, K, V):
#     d_k = K.shape[1]
#     return softmax(Q @ K.T / sqrt(d_k)) @ V




# Decoder - 
# Decoder Block - 
# Output Embedding -> Masked MHCA -> Resdiual Conn. & Norm -> 
#   Encoder Output Added -> MHCA -> Residual Conn. & Norm -> 
#   FNN -> Residual Conn. & Norm -> Linear -> Softmax