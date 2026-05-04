import torch
import torch.nn as nn
import math
from .encoding import RotaryPositionalEmbedding


class MultiHeadSelfAttention(nn.Module):  # For encoder
    def __init__(
            self,
            embed_dim : int,
            num_heads : int,
            dropout : float,
        ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads

        # embed_dim must be divisible by num_heads
        assert embed_dim % num_heads == 0, (embed_dim, num_heads)
        self.d_k = embed_dim // num_heads
        assert self.d_k % 2 == 0, self.d_k

        self.rope = RotaryPositionalEmbedding()

        self.linear_proj_qkv = nn.Linear(embed_dim, 3*embed_dim)
        self.softmax = nn.Softmax(dim=-1)  # axis to normalise over
        self.attn_dropout = nn.Dropout(p=dropout)  # includes dropout for regularisation
        self.proj_dropout = nn.Dropout(p=0.5*dropout)
        self.linear_out = nn.Linear(embed_dim, embed_dim)  # context sharing across heads

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x has shape [B, 100, 512], we have 8 attention heads
        batch_size, num_tokens, _ = x.shape

        # linear projections to Q, K, V matricies
        qkv: torch.Tensor = self.linear_proj_qkv(x)
        q, k, v = qkv.split(self.embed_dim, dim=-1)  # [B, 100, 512]

        # reshape for attention heads
        q = q.view(batch_size, num_tokens, self.num_heads, self.d_k).transpose(1, 2).contiguous()  # [B, 8, 100, 64]
        k = k.view(batch_size, num_tokens, self.num_heads, self.d_k).transpose(1, 2).contiguous()
        v = v.view(batch_size, num_tokens, self.num_heads, self.d_k).transpose(1, 2).contiguous()

        # apply RoPE to q and k, per head
        # x' = x * cos(O) - y * sin(O)
        # y' = x * sin(O) + y * cos(O)
        q, k = self.rope.forward(q, k)

        # scaled dot-product attention
        attention_matrix = torch.matmul(q, k.transpose(2, 3)) / math.sqrt(self.d_k)
        # mask as a form of virtual padding for missing tokens
        if mask is not None:
            attention_matrix += mask
        # softmax
        attention_matrix = self.softmax(attention_matrix)  # [B, 8, 100, 100]
        attention_matrix = self.attn_dropout(attention_matrix)

        # contex, as weighted sum of values
        context = torch.matmul(attention_matrix, v)  # [B, 8, 100, 64]

        # concatenation
        context = context.transpose(1, 2).contiguous().view(batch_size, num_tokens, self.embed_dim)  # [B, 100, 512]

        # cross-head context sharing
        out = self.linear_out(context)  # [B, 100, 512]
        out = self.proj_dropout(out)

        return out


class MultiHeadCrossAttention(nn.Module):  # For decoder
    def __init__(
            self,
            embed_dim : int,
            num_heads : int,
            dropout : float,
            ):
        super().__init__()
        # K and V from encoder stack
        # Q is learnable query embeddings

        self.embed_dim = embed_dim
        self.num_heads = num_heads

        assert embed_dim % num_heads == 0, "Model dimension must be divisible by the number of attention heads."
        self.d_k = embed_dim // num_heads

        self.linear_proj_q = nn.Linear(embed_dim, embed_dim)
        self.linear_proj_kv = nn.Linear(embed_dim, 2*embed_dim)
        self.softmax = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(p=dropout)
        self.linear_out = nn.Linear(embed_dim, embed_dim)
    
    def forward(self, q_learnable: torch.Tensor, encoder_out: torch.Tensor) -> torch.Tensor:
        batch_size = encoder_out.shape[0]
        num_query = q_learnable.shape[1]
        num_embed = encoder_out.shape[1]

        # linear projections to Q, K, V matricies
        q:  torch.Tensor = self.linear_proj_q(q_learnable)
        kv: torch.Tensor = self.linear_proj_kv(encoder_out)
        k, v = kv.split(self.embed_dim, dim=-1)
        
        # reshape for attention heads
        q = q.view(batch_size, num_query, self.num_heads, self.d_k).transpose(1, 2).contiguous()
        k = k.view(batch_size, num_embed, self.num_heads, self.d_k).transpose(1, 2).contiguous()
        v = v.view(batch_size, num_embed, self.num_heads, self.d_k).transpose(1, 2).contiguous()

        # matmul : QxDk • DkxT = QxT
        attention = self.softmax(torch.matmul(q, k.transpose(2, 3)) / math.sqrt(self.d_k))
        attention = self.dropout(attention)

        # context : QxT • TxDk = QxDk
        context = torch.matmul(attention, v)

        # concatenate
        context = context.transpose(1, 2).contiguous().view(batch_size, num_query, self.embed_dim)

        # cross head context sharing
        out = self.linear_out(context)

        return out














# NOTE Might use, may deprecate

class SelfAttention(nn.Module):  # Single head attention
    def __init__(
            self,
            embed_dim : int,
            dropout : float,
            ):
        super().__init__()
        self.embed_dim = embed_dim
        self.linear_proj_q = nn.Linear(embed_dim, embed_dim)
        self.linear_proj_k = nn.Linear(embed_dim, embed_dim)
        self.linear_proj_v = nn.Linear(embed_dim, embed_dim)

        self.softmax = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(p=dropout)
        self.linear_out = nn.Linear(embed_dim, embed_dim)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q: torch.Tensor = self.linear_proj_q(x)
        k: torch.Tensor = self.linear_proj_k(x)
        v: torch.Tensor = self.linear_proj_v(x)

        attention_matrix = self.softmax(q.matmul(k.transpose(1, 2)) / math.sqrt(self.embed_dim))
        attention_matrix = self.dropout(attention_matrix)

        context = torch.matmul(attention_matrix, v)
        out = self.linear_out(context)
        return out