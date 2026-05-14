import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import os

from wireless.csi_prediction.transformers.modules.model import TransformerEncoderCSI100
from wireless.csi_prediction.transformers.modules.data import randperm_rb_group, to_dataloaders
from wireless.csi_prediction.transformers.modules.training import train
from wireless.csi_prediction.transformers.modules.losses import ProximityCrossEntropyLoss, ExpectedOrdinalLoss


# cv_fold = 1  # 2, 3, 4, 5
random_seeds = [2,4,8,16,32]
# seed = random_seeds[cv_fold-1]
# torch.manual_seed(seed)  # NOTE requires full rerun to be deterministic

# bs_number = 1  # knob to change which bs to train on XXX
subset_size = None

embed_dim = 384
n_tokens = 100
w_i11 = True
n_fields = 5 if w_i11 else 4
field_dims = [4,16,16,24,5] if w_i11 else [4,16,16,5]
tau = [0.4, 0.7, 0.7, 0.9, 0.4]
wrap = [False, False, False, True, False]
n_attn_heads = 4
n_blocks = 1
dropout = 0.25

n_components = 12

batch_size = 512
epochs = 400
warmup_epochs = 200
weight_decay = 1e-2  # l2 norm causing weight decay - regularisation
learning_rate = 1e-3
T_0 = 10
T_mult = 1
eta_min = 1e-4  # learning rate min
val_ratio = 1/11  # of total size (11 million)
tst_ratio = 1/11  # of total size (11 million)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
path_data = "./data/by_bs/"
path_results = "./results/TECSI100/"

# print("cv fold", cv_fold)
# print("seed", seed)
print("device", device)


# Experiment: Ordinal Loss (E[Ordinal] and CDF losses)
bs_number = 1
for cv_fold in [1,2,3,4,5]:
    seed = random_seeds[cv_fold-1]
    torch.manual_seed(seed)  # NOTE requires full rerun to be deterministic

    # Instantiation - Model and Components
    te_csi100 = TransformerEncoderCSI100(
        embed_dim=embed_dim,
        w_i11=w_i11,
        n_components=n_components,
        field_dims=field_dims,
        n_attn_heads=n_attn_heads,
        n_blocks=n_blocks,
        dropout=dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(te_csi100.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer=optimizer, T_0=T_0, T_mult=T_mult, eta_min=eta_min)
    # pce = ProximityCrossEntropyLoss(k=field_dims, tau=tau, wrap=wrap, device=device)
    eol = ExpectedOrdinalLoss()  # NOTE ordinal loss comparison

    # Loading & Formatting - Data
    data_bs: torch.Tensor = torch.load(path_data+f"data_bs{bs_number}").to(device)
    data_bs = randperm_rb_group(data_bs).reshape(10*11_000, 100, -1)
    print(data_bs.shape)
    component_split = [5, 5, 12]
    assert sum(component_split) == data_bs.size(-1)

    dl_trn, dl_val, dl_tst, trn_index, val_index, tst_index = to_dataloaders(
        data=data_bs, component_splits=component_split, batch_size=batch_size, 
        tst_ratio=tst_ratio, val_ratio=val_ratio, size=subset_size,
    )
    print(len(dl_trn), trn_index.shape, *trn_index[:3].tolist(), "...", *trn_index[-3:].tolist())
    print(len(dl_val), val_index.shape, *val_index[:3].tolist(), "...", *val_index[-3:].tolist())
    print(len(dl_tst), tst_index.shape, *tst_index[:3].tolist(), "...", *tst_index[-3:].tolist())

    # Training 
    train(
        model=te_csi100,
        dl_trn=dl_trn,
        dl_val=dl_val,
        dl_tst=dl_tst,
        optimizer=optimizer,
        scheduler=scheduler,
        # loss_fn=pce,
        loss_fn=eol,
        device=device,
        epochs=epochs,
        warmup_epochs=warmup_epochs,
        patience=None,
        path=path_results,
        bs_number=bs_number,
        cv_fold=cv_fold,
    )

    print(path_results+f"BS{bs_number}/statedict{cv_fold}.pth")
    torch.save(obj=te_csi100.state_dict(), f=path_results+f"BS{bs_number}/statedict{cv_fold}.pth")

