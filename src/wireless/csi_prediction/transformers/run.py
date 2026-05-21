import torch

from wireless.csi_prediction.transformers.modules.model import TransformerEncoderCSI100
from wireless.csi_prediction.transformers.modules.data import randperm_rb_group, to_dataloaders
from wireless.csi_prediction.transformers.modules.training import train, EarlyStopper, ResultWriter
from wireless.csi_prediction.transformers.modules.losses import ProximityCrossEntropyLoss, ExpectedOrdinalLoss, EarthMoversDistanceLoss

from wireless.csi_prediction.config import random_seeds, UE, PL, RB
from wireless.csi_prediction.config import batch_size, n_conditions, row_split, col_split
from wireless.csi_prediction.config import embed_dim, T, K, field_dims, n_attn_heads, n_blocks, dropout
from wireless.csi_prediction.config import epochs, warmup, patience, weight_decay, learning_rate, t_0, t_mult, eta_min
from wireless.csi_prediction.config import tau, wrap

# TODO
# - add to discussion of further model improvements... PCE non symmetrical distribution
#   probability mass. Only distributed probability mass below target value, meaning higher
#   penalty for overshooting true label than undershooting, reflects the outage penalty
#   and could proability decrease Rate Loss / Outage further despite increasing NMAE. 
#   Though it is unclear if that is the metric we want to optimize, crude rate estimation heuristic. 

# NOTE Experiment: Ordinal Loss (E[Ordinal] and CDF losses)
bs_number = 1
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
path_data    = f"./data/by_bs/bs{bs_number}"
path_results = f"./results/tecsi/bs{bs_number}/"

for cv_fold in [1, 2, 3, 4, 5]:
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

    # vv wants lr=1e-3 annealing to 1e-4
    pce = ProximityCrossEntropyLoss(k=field_dims, tau=tau, wrap=wrap, device=device)
    # vv unsure about best lr
    eo  = ExpectedOrdinalLoss()
    # vv requires lr=1e-4 annealing to 1e-5
    emd = EarthMoversDistanceLoss(field_dims=field_dims, device=device)

    # Loading and formatting data
    data_bs: torch.Tensor = torch.load(path_data, weights_only=True).to(device)
    data_bs = randperm_rb_group(data_bs).reshape(PL*UE, RB, -1)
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
        loss_fn = pce,
        dl_trn = dl_trn,
        dl_val = dl_val,
        dl_tst = dl_tst,
        epochs = epochs,
        warmup = warmup,
        scheduler = scheduler,
        stopper = stopper,
        writer = writer,
    )

    print(path_results+f"statedict{cv_fold}.pth")
    torch.save(obj=model.state_dict(), f=path_results+f"statedict{cv_fold}.pth")

