#%%
import torch

from wireless.csi_prediction.transformers.modules.model import TransformerEncoderCSI100
from wireless.csi_prediction.transformers.modules.encoding import CSIEncoder, ConditionEncoder
from wireless.csi_prediction.transformers.modules.data import randperm_rb_group, to_dataloaders
from wireless.csi_prediction.transformers.modules.training import train_one_epoch, evaluate
from wireless.csi_prediction.transformers.modules.losses import ProximityCrossEntropyLoss

from wireless.csi_prediction.config import random_seeds, UE, PL, RB
from wireless.csi_prediction.config import batch_size, n_conditions, row_split, col_split
from wireless.csi_prediction.config import embed_dim, T, K, field_dims, n_attn_heads, n_blocks, dropout
from wireless.csi_prediction.config import epochs, warmup, patience, weight_decay, learning_rate, t_0, t_mult, eta_min
from wireless.csi_prediction.config import tau, wrap


#%%
bs_number = 1
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
path_data = f"./data/by_bs/bs{bs_number}"
path_results = f"./results/tecsi/bs{bs_number}"


cv_fold = 1  # 2, 3, 4, 5
seed = random_seeds[cv_fold-1]
torch.manual_seed(seed)  # NOTE requires full rerun to be deterministic
print("cv fold", cv_fold)
print("seed", seed)
print("device", device)
# print(torch.cuda.get_device_name(0))


#%%
data_bs: torch.Tensor = torch.load(path_data).to(device)
data_bs = randperm_rb_group(data_bs)
data_bs = data_bs.reshape(PL*UE, RB, -1)

batch_bs = data_bs[:batch_size]
print(batch_bs.shape)

# (5) csi_src : ri, cqi1, cqi2, i11, i13  [0,1,2,3,4]
# (5) csi_tgt : ri, cqi1, cqi2, i11, i13  [5,6,7,8,9]
# (1) pl      : pl                        [10]
# (1) rb      : rb                        [11]
# (2) azi_i11 : cos, sin                  [12,13]
# (2) dxy     : dx, dy                    [14,15]   # XXX deprecated but still included in stored data
# (3) uxyz    : ux, uy, uz                [16,17,18]
# (1) lr      : lr                        [19]
# (2) azi     : cos, sin                  [20,21]   # XXX deprecated but still included in stored data

component_split = [5, 5, 1, 1, 2, 2, 3, 1, 2]
assert sum(component_split) == batch_bs.size(-1)
csi_src, csi_tgt, pl, rb, azi_i11, dxy, uxyz, lr, azi = batch_bs.split(component_split, dim=2)


#%%
# test csi encoder
csi_encoder = CSIEncoder(embed_dim).to(device)
csi_emb = csi_encoder.forward(csi_src)
print(csi_emb.shape)


#%%
conditions = torch.cat([pl, rb, azi, dxy, uxyz, lr, azi], dim=-1)

# test condition encoder
condition_encoder = ConditionEncoder(embed_dim, n_conditions).to(device)
condition_emb = condition_encoder.forward(conditions)
print(condition_emb.shape)


#%%
model = TransformerEncoderCSI100(
    embed_dim=embed_dim,
    n_conditions=n_conditions,
    field_dims=field_dims,
    n_attn_heads=n_attn_heads,
    n_blocks=n_blocks,
    dropout=dropout,
).to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
pce = ProximityCrossEntropyLoss(k=field_dims, tau=tau, wrap=wrap, device=device)

logits = model.forward(csi_src, conditions)
[l.shape for l in logits]


#%%
dl_trn, dl_val, dl_tst, = to_dataloaders(
    data = data_bs,
    row_split = row_split,
    col_split = col_split,
    batch_size = batch_size, 
)


#%%
loss, accs, maes = train_one_epoch(
    model=model,
    dataloader=dl_trn,
    optimizer=optimizer,
    loss_fn=pce,
)
print("Loss", loss)
print("Accs", accs)
print("MAEs", maes)


#%%
loss, accs, maes = evaluate(
    model=model,
    dataloader=dl_val,
    loss_fn=pce,
)
print("Loss", loss)
print("Accs", accs)
print("MAEs", maes)
