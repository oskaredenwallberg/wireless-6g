# NOTE HACK This entire file is a bit hacky - mostly to get the new results fast
# This file is meant to compute the NMAE per power level for the BS1 2.4M model.

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from wireless.csi_prediction.transformers.modules.data import randperm_rb_group, to_dataloaders
from wireless.csi_prediction.transformers.modules.model import load_model

# HACK
from wireless.csi_prediction.transformers.modules.training import flatten_tokens, csi_predictions, combine_pmi, head_mae

from wireless.csi_prediction.config import random_seeds, UE, PL, RB
from wireless.csi_prediction.config import batch_size, row_split, col_split
from wireless.csi_prediction.config import T

torch.set_printoptions(precision=3, sci_mode=False)


# NMAE by power level
def evaluate_by_power(
        model : nn.Module,
        dataloader : DataLoader,
    ) -> tuple[list]:
    model.eval()
    device = next(model.parameters()).device

    power_maes = torch.zeros((10, 6), dtype=torch.float32, device=device)
    power_counts = torch.zeros(10, dtype=torch.long, device=device)

    with torch.no_grad():
        for csi_src, csi_tgt, conditions in dataloader:
            csi_src: torch.Tensor
            csi_tgt: torch.Tensor
            conditions: torch.Tensor
            csi_src = csi_src.to(device).long()
            csi_tgt = csi_tgt.to(device).long()
            conditions = conditions.to(device).float()
            logits = model(csi_src, conditions)
            power = conditions[:, :, 0].reshape(-1).long()

            # flatten (K = num fields, i.e. 5; C = field cardinality)
            logits = [flatten_tokens(l) for l in logits]  # [K, B, 100, C] -> [K, B*100, C]
            csi_tgt = flatten_tokens(csi_tgt)             #    [B, 100, K] ->    [B*100, K]

            csi_prd = csi_predictions(logits)
            csi_prd = torch.cat([csi_prd, combine_pmi(csi_prd)], dim=1)
            csi_tgt = torch.cat([csi_tgt, combine_pmi(csi_tgt)], dim=1)
            assert csi_prd.size(1) == 6, csi_prd.shape
            assert csi_tgt.size(1) == 6, csi_tgt.shape
            assert power.shape[0] == csi_prd.shape[0]

            for pl in range(1, 11):
                mask = power == pl
                n = mask.sum()
                if n > 0:
                    mae = head_mae(csi_prd[mask], csi_tgt[mask])
                    power_maes[pl - 1] += mae * n
                    power_counts[pl - 1] += n

    mean_maes_by_power = (power_maes / power_counts.unsqueeze(1))

    return mean_maes_by_power.cpu()


def main():
    bs_number = 5
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fold_mae = []
    
    path_data = f"./data/by_bs/data_bs{bs_number}"
    
    for cv_fold in [1, 2, 3, 4, 5]:
        seed = random_seeds[cv_fold-1]
        torch.manual_seed(seed)
        print(f"BS{bs_number}, fold {cv_fold}")

        model = load_model(path=f"./results/pdct/BS{bs_number}/statedict{cv_fold}.pth", device=device)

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

        fold_mae.append(evaluate_by_power(model, dl_tst) * 100)

    fold_mae = torch.stack(fold_mae)
    cols = ["mae_ri", "mae_cqi1", "mae_cqi2", "mae_i11", "mae_i13", "mae_pmi"]
    plvl = list(range(1, 11))

    df_nmae_u = pd.DataFrame(data=fold_mae.mean(dim=0).numpy(), columns=cols, index=plvl)
    df_nmae_s = pd.DataFrame(data=fold_mae.std(dim=0).numpy(), columns=cols, index=plvl,)

    df_nmae_u.to_csv(f"./results/pdct/bs_nmae_by_power/mean{bs_number}.csv")
    df_nmae_s.to_csv(f"./results/pdct/bs_nmae_by_power/std{bs_number}.csv")

    # NOTE Continue here
    # Load in all mae by power level in plots and plot average over base stations.

if __name__=="__main__":
    main()
