import torch

from wireless.csi_prediction.transformers.modules.data import randperm_rb_group
from wireless.csi_prediction.transformers.modules.metrics import combine_pmi, head_mae

from wireless.csi_prediction.config import random_seeds, UE, PL, RB
from wireless.csi_prediction.config import batch_size, n_conditions, row_split, col_split


def run_predictor_cv(
        predictor,
        data_bs1: torch.Tensor,
        cv: int,
) -> torch.Tensor:
    nmae = torch.full((cv, 6), fill_value=torch.nan, dtype=torch.float)
    csi_src = []
    csi_prd = []
    csi_tgt = []

    for fold in range(cv):
        _ = torch.manual_seed(random_seeds[fold])

        bs1 = randperm_rb_group(data_bs1)
        bs1 = bs1.reshape(PL*UE, RB, -1)
        trn, _, tst = bs1.split(row_split, dim=0)
        trn = trn.reshape(row_split[0]*RB, -1)
        tst = tst.reshape(row_split[2]*RB, -1)

        predictor.fit(trn)
        prd = predictor.predict(tst).long()
        src, tgt, _ = tst.split(col_split, dim=1)
        src = src.long()
        tgt = tgt.long()

        tgt = torch.cat([tgt, combine_pmi(tgt)], dim=1)
        prd = torch.cat([prd, combine_pmi(prd)], dim=1)

        nmae[fold] = head_mae(prd, tgt)
        csi_src.append(src)
        csi_tgt.append(tgt)
        csi_prd.append(prd)

    csi_src = torch.cat(csi_src, dim=0)
    csi_tgt = torch.cat(csi_tgt, dim=0)
    csi_prd = torch.cat(csi_prd, dim=0)

    return nmae, csi_src, csi_tgt, csi_prd
