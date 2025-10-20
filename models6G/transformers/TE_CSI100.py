import torch
import torch.nn as nn

from transformer_modules.encoding import LearnablePositionalEncoding

# FIXME Will need adjustments to new format #
# Ablation study where I test how different techniques will affect the performance of the model


class EncoderBlock(nn.Module):
    ...  # FIXME

class TransformerEncoder(nn.Module):
    def __init__(
            self,
            in_features : int = 5,
            embed_dim : int = 512,
            num_tokens : int = 100,
            num_heads : int = 8,
            out_features : int = 65,
            dropout : float = 0.2,
            num_blocks = 2,  # num encoder blocks
            ):
        super().__init__()
        self.pe = LearnablePositionalEncoding(embed_dim, num_tokens)
        self.input_embed = nn.Linear(in_features, embed_dim)
        self.encoder_stack = nn.ModuleList([
            EncoderBlock(embed_dim, num_tokens, num_heads, 2*embed_dim, dropout)
            for _ in range(num_blocks)
        ])
        self.prediction_head = nn.Linear(embed_dim, out_features)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_embed(x) + self.pe(x)
        for encoder_block in self.encoder_stack:
            x = encoder_block(x)
        logits = self.prediction_head(x)
        return logits



def main():
    import numpy as np
    t = torch.tensor(np.random.rand(2, 100, 5), dtype=torch.float32)
    csi = [2, 14, 6, 23, 1]
    te = TransformerEncoder()
    logits = te(t)
    softmax = nn.Softmax(dim=-1)
    print(softmax(logits))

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