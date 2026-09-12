import torch

from wireless.csi_prediction.transformers.modules.model import TransformerEncoderCSI100
from wireless.csi_prediction.transformers.modules.data import randperm_rb_group, to_dataloader, drop_power
from wireless.csi_prediction.transformers.modules.training import train, EarlyStopper, ResultWriter
from wireless.csi_prediction.transformers.modules.losses import ProximityCrossEntropyLoss, ExpectedOrdinalLoss, EarthMoversDistanceLoss

from wireless.csi_prediction.config import random_seeds, UE, PL, RB
from wireless.csi_prediction.config import batch_size, n_conditions, split_ue, split_feature
from wireless.csi_prediction.config import embed_dim, T, K, field_dims, n_attn_heads, n_blocks, dropout
from wireless.csi_prediction.config import epochs, warmup, patience, weight_decay, learning_rate, t_0, t_mult, eta_min
from wireless.csi_prediction.config import tau, wrap


def main():
    bs_number = 1
    power_to_drop = 1
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    path_data    = f"./data/by_bs/data_bs{bs_number}"
    path_results = f"./results/pdct/BS{bs_number}/"

    for cv_fold in [1, 2, 3, 4, 5]: 
        seed = random_seeds[cv_fold-1]
        torch.manual_seed(seed)
        print("device", device)

        # model
        model = TransformerEncoderCSI100(
            embed_dim = embed_dim,
            n_conditions = n_conditions,
            field_dims = field_dims,
            n_attn_heads = n_attn_heads,
            n_blocks = n_blocks,
            dropout = dropout,
        ).to(device)

        # helpers
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer=optimizer, T_0=t_0, T_mult=t_mult, eta_min=eta_min)
        stopper   = EarlyStopper(patience=patience)
        writer    = ResultWriter(path_results, bs_number, cv_fold)

        # loss
        pce = ProximityCrossEntropyLoss(k=field_dims, tau=tau, wrap=wrap, device=device) # wants lr=1e-3 annealing to 1e-4
        # eo  = ExpectedOrdinalLoss() # unsure about best lr
        # emd = EarthMoversDistanceLoss(field_dims=field_dims, device=device) # requires lr=1e-4 annealing to 1e-5

        # load data
        data: torch.Tensor = torch.load(path_data, weights_only=True).to(device)
        F = sum(split_feature)

        # split dataset
        trn, val, tst = data.split(split_ue, dim=1)

        # power hold-out
        if power_to_drop is not None:
            trn = drop_power(trn, power=power_to_drop)
            val = drop_power(val, power=power_to_drop)

        # shuffle data
        trn = randperm_rb_group(trn).reshape(-1, RB, F)  # [ 9*9000, 100, 18] [PL*UE, RB, F]
        val = randperm_rb_group(val).reshape(-1, RB, F)  # [ 9*1000, 100, 18]
        tst = randperm_rb_group(tst).reshape(-1, RB, F)  # [10*1000, 100, 18]

        # to dataloaders
        dl_trn = to_dataloader(trn, batch_size=batch_size)
        dl_val = to_dataloader(val, batch_size=batch_size)
        dl_tst = to_dataloader(tst, batch_size=batch_size)

        # training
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

        # log and save
        print(path_results+f"statedict{cv_fold}.pth")
        # torch.save(obj=model.state_dict(), f=path_results+f"statedict{cv_fold}.pth")

if __name__ == "__main__":
    main()