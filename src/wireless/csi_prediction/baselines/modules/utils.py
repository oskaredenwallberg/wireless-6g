import torch
from wireless.csi_prediction.config import random_seeds
from wireless.csi_prediction.transformers.modules.data import randperm_rb_group
from wireless.csi_prediction.transformers.modules.metrics import combine_pmi, head_mae

def run_predictor_cv(
        predictor,
        data_bs1: torch.Tensor,
        cv: int,
) -> torch.Tensor:
    nmae = torch.full((cv, 6), fill_value=torch.nan, dtype=torch.float)

    for fold in range(cv):
        _ = torch.manual_seed(random_seeds[fold])

        PL, UE, RB, F = data_bs1.shape
        bs1 = randperm_rb_group(data_bs1)
        bs1 = bs1.reshape(PL*UE*RB, F)
        trn, _, tst = bs1.split([9000_000, 1000_000, 1000_000], dim=0)

        predictor.fit(trn)
        csi_prd = predictor.predict(tst).long()
        csi_tst = tst[:, 5:10].long()
        csi_tst = torch.cat([csi_tst, combine_pmi(csi_tst)], dim=1)
        csi_prd = torch.cat([csi_prd, combine_pmi(csi_prd)], dim=1)

        nmae[fold] = head_mae(csi_prd, csi_tst)

    return nmae
