import torch
from wireless.csi_prediction.transformers.modules.model import TransformerEncoderCSI100

embed_dim = 384
n_conditions = 12
field_dims = [4, 16, 16, 24, 5]
n_attn_heads = 4
n_blocks = 1
dropout = 0.25
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

te_csi100 = TransformerEncoderCSI100(
    embed_dim=embed_dim,
    n_conditions=n_conditions,
    field_dims=field_dims,
    n_attn_heads=n_attn_heads,
    n_blocks=n_blocks,
    dropout=dropout,
).to(device)

# trainable params
parameter_count = sum(p.numel() for p in te_csi100.parameters() if p.requires_grad)
print(f"Trainable parameter count: {parameter_count}")

# memory usage storing parameters
parameter_count_all = sum(p.numel() for p in te_csi100.parameters())
memory_usage_stored = 4* parameter_count_all / 1024**2
print(f"Memory usage: {round(memory_usage_stored, 2)} MB")


# TECSI
# Trainable parameter count: 2425413
# Memory usage: 9.25 MB
# Model (1bl) FLOPs: 504094400

# TECSI w/o MHSA
# Trainable parameter count: 1834053
# Memory usage: 7.0 MB
# Model (1bl) FLOPs: 370297600

# FiLM FNN (TECSI with MHSA replaced by FNN)
# Trainable parameter count: 2425029
# Memory usage: 9.25 MB
# Model (1bl) FLOPs: 488723200