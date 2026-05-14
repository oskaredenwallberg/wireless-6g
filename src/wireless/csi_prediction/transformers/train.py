import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import os

from wireless.csi_prediction.transformers.modules.model import TransformerEncoderCSI100
from wireless.csi_prediction.transformers.modules.data import randperm_rb_group, to_dataloaders
from wireless.csi_prediction.transformers.modules.training import train, EarlyStopper, ResultWriter
from wireless.csi_prediction.transformers.modules.losses import ProximityCrossEntropyLoss, ExpectedOrdinalLoss, EarthMoversDistanceLoss

random_seeds = [  2,  4,  8, 16, 32]
UE = 11000
PL = 10
RB = 100

# data params
batch_size = 512
n_conditions = 12
col_split = [5, 5, n_conditions]   # src, tgt, cnd
row_split = [90000, 10000, 10000]  # 110000 total

# model params
embed_dim = 384
T = 100 # num tokens
K = 5   # num fields
field_dims = [4, 16, 16, 24, 5]
n_attn_heads = 4
n_blocks = 1
dropout = 0.25

# training params
epochs = 400
warmup = 200  # num epochs before learning-rate scheduler becomes active
patience = None
weight_decay = 1e-2  # l2 norm causing weight decay - regularisation
learning_rate = 1e-3
t_0 = 10
t_mult = 1
eta_min = 1e-4  # learning rate min

# PCE params
tau  = [0.4,   0.7,   0.7,   0.9,  0.4  ]
wrap = [False, False, False, True, False]



# NOTE Experiment: Ordinal Loss (E[Ordinal] and CDF losses)
bs_number = 1
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
path_data  = f"./data/by_bs/data_bs{bs_number}"
path_results = f"./results/tecsi/bs{bs_number}"

for cv_fold in [1,2,3,4,5]:
    seed = random_seeds[cv_fold-1]
    torch.manual_seed(seed)
    print("device", device)

    # Instantiating model and components
    model = TransformerEncoderCSI100(
        embed_dim = embed_dim,
        n_conditions = n_conditions,
        field_dims = field_dims,
        n_attn_heads = n_attn_heads,
        n_blocks = n_blocks,
        dropout = dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer=optimizer, T_0=t_0, T_mult=t_mult, eta_min=eta_min)
    stopper   = EarlyStopper(patience=patience)
    writer    = ResultWriter(path_results, bs_number, cv_fold)
    
    pce = ProximityCrossEntropyLoss(k=field_dims, tau=tau, wrap=wrap, device=device)
    eo  = ExpectedOrdinalLoss()
    emd = EarthMoversDistanceLoss()

    # Loading and formatting data
    data_bs: torch.Tensor = torch.load(path_data).to(device)
    data_bs = randperm_rb_group(data_bs).reshape(PL*UE, T, -1)
    assert data_bs.shape == (sum(row_split), T, sum(col_split)), data_bs.shape

    dl_trn, dl_val, dl_tst = to_dataloaders(
        data = data_bs, 
        row_split = row_split, 
        col_split = col_split, 
        batch_size = batch_size
    )

    # Training
    train(
        model = model,
        optimizer = optimizer,
        loss_fn = eo,
        dl_trn = dl_trn,
        dl_val = dl_val,
        dl_tst = dl_tst,
        epochs = epochs,
        warmup = warmup,
        scheduler = scheduler,
        stopper = stopper,
        writer = writer,
    )

    print(path_results+f"/statedict{cv_fold}.pth")
    torch.save(obj=model.state_dict(), f=path_results+f"/statedict{cv_fold}.pth")

