import torch

from wireless.csi_prediction.transformers.modules.data import randperm_rb_group, to_dataloaders
from wireless.csi_prediction.transformers.modules.metrics import csi_predictions
from wireless.csi_prediction.transformers.modules.model import load_model
from wireless.csi_prediction.transformers.modules.training import flatten_tokens
from wireless.power_allocation.modules.metrics import rate_total, overestimate_mask

from wireless.csi_prediction.config import random_seeds, UE, PL, RB
from wireless.csi_prediction.config import batch_size, n_conditions, row_split, col_split


def infer_csi(
        path_data: str, 
        path_statedict: str,
        device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

    csi_src = []
    csi_tgt = []
    csi_prd = []

    for cv_fold in [1, 2, 3, 4, 5]:
        seed = random_seeds[cv_fold-1]
        torch.manual_seed(seed)

        model = load_model(path_statedict+f"statedict{cv_fold}.pth", device)
        data  = torch.load(path_data, weights_only=True).to(device)

        data = randperm_rb_group(data).reshape(PL*UE, RB, -1)
        _, _, dl_tst = to_dataloaders(data, row_split, col_split, batch_size)

        for (src, tgt, cnd) in dl_tst:
            src: torch.Tensor
            tgt: torch.Tensor
            cnd: torch.Tensor
            src = src.to(device).long()
            tgt = tgt.to(device).long()
            cnd = cnd.to(device).float()
        
            with torch.inference_mode():
                logits = model(src, cnd)
            logits = [flatten_tokens(l) for l in logits]
            prd = csi_predictions(logits)

            csi_src.append(src.reshape(-1, 5))
            csi_tgt.append(tgt.reshape(-1, 5))
            csi_prd.append(prd.reshape(-1, 5))

    csi_src = torch.cat(csi_src, dim=0)
    csi_tgt = torch.cat(csi_tgt, dim=0)
    csi_prd = torch.cat(csi_prd, dim=0)

    return csi_src, csi_tgt, csi_prd


def rate_stats(csi_tgt: torch.Tensor, csi_prd: torch.Tensor):
    rate_prd = rate_total(csi_prd)
    rate_tgt = rate_total(csi_tgt)

    outage_mask = overestimate_mask(csi_prd, csi_tgt)
    outage_mask[:] = False  # HACK remove mask
    rate_prd[outage_mask] = 0.0

    err = rate_tgt - rate_prd
    mae = err.abs().mean() / 1e3
    std = err.std() / 1e3

    print(f"MAE          : {round(mae.item(),  4)} Kbps")
    print(f"STD          : {round(std.item(),  4)} Kbps")

    ratio  = 100 * rate_prd.mean() / rate_tgt.mean()
    outage = 100 * outage_mask.float().mean()

    print(f"RATE RATIO   : {round(ratio.item(),  4)}%")
    print(f"OUTAGE RATE  : {round(outage.item(), 4)}%")


if __name__=="__main__":
    # This is meant to load in the saved models from statedicts, pair them with the
    # correct random BS data split, and infer the predicted CSI from the inputs.
    # csi src, tgt and prd are returned together and can be used to compute the 
    # physical transmission rate (heuristic, simplified), Results can be seen below.
    # Any overshooting in RI, CQI1, CQI1 instantly sets the rate to 0 for the model due to BLER.
    # Turse estimate but better than ignoring the overshooting.

    # NOTE Note to future self:
    # - When loading in statedict, adjust model architecture by commenting out
    #   blocks (norm, film etc layers) in the model, not just forward function
    # - For BS1 wo FiLM in particular, it keeps the film in the constructor
    #   but removes them in the forward function. Still works, just a bit inconsistent.

    model = "BS1"  # normal tecsi
    # model = "BS1_FiLM_FNN"  # √ NOTE replace MHSA by FNN
    # model = "BS1_LossCE"    # √
    # model = "BS1_LossEMD"   # √
    # model = "BS1_LossEO"    # √
    # model = "BS1_wo_CosLR"  # √
    # model = "BS1_wo_FiLM"   # √ NOTE remove FiLM layers
    # model = "BS1_wo_MHSA"   # √ NOTE remove MHSA and surrounding Norm1 and FiLM1

    path_data = "./data/by_bs/bs1"
    path_dict = f"./results/statedict/{model}/"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _, csi_tgt, csi_prd = infer_csi(path_data, path_dict, device)
    undershoot = 0  # reduce CQI1 by 1 to avoid overshooting tgt, thus settin rate to 0
    i_cqi1 = 1
    csi_prd[csi_prd[:, i_cqi1] >= undershoot, i_cqi1] -= undershoot
    print(model)
    rate_stats(csi_tgt, csi_prd)

# BS1                               BS1 (no outage mask)                BS1 (CQI1 - 1 if CSQ1>1)
# MAE          : 114.2383 Kbps      MAE          : 17.8521 Kbps         MAE          : 125.8138 Kbps
# STD          : 407.8142 Kbps      STD          : 60.8899 Kbps         STD          : 321.3064 Kbps
# RATE RATIO   : 87.411%            RATE RATIO   : 100.3773%            RATE RATIO   : 86.1354%
# OUTAGE RATE  : 10.4892%           OUTAGE RATE  : 0.0%                 OUTAGE RATE  : 5.0836%

# BS1_FiLM_FNN                      BS1_FiLM_FNN (no outage mask)
# MAE          : 121.9915 Kbps      MAE          : 19.905 Kbps
# STD          : 426.9511 Kbps      STD          : 67.5265 Kbps
# RATE RATIO   : 86.543%            RATE RATIO   : 100.4122%
# OUTAGE RATE  : 10.7152%           OUTAGE RATE  : 0.0%

# BS1_wo_FiLM                       BS1_wo_FiLM (no outage mask)
# MAE          : 189.8026 Kbps      MAE          : 33.3517 Kbps
# STD          : 500.3032 Kbps      STD          : 89.1838 Kbps
# RATE RATIO   : 79.0839%           RATE RATIO   : 100.8355%
# OUTAGE RATE  : 17.0095%           OUTAGE RATE  : 0.0%

# BS1_wo_MHSA                       BS1_wo_MHSA (no outage mask)
# MAE          : 153.645 Kbps       MAE          : 25.8063 Kbps
# STD          : 467.9352 Kbps      STD          : 78.2418 Kbps
# RATE RATIO   : 83.0611%           RATE RATIO   : 100.62%
# OUTAGE RATE  : 13.4693%           OUTAGE RATE  : 0.0%

# BS1_wo_CosLR                      BS1_wo_CosLR (no outage mask)
# MAE          : 137.1594 Kbps      MAE          : 22.7835 Kbps
# STD          : 439.4042 Kbps      STD          : 71.3 Kbps
# RATE RATIO   : 84.8851%           RATE RATIO   : 100.4066%
# OUTAGE RATE  : 12.4007%           OUTAGE RATE  : 0.0%

# BS1_LossCE                        BS1_LossCE (no outage mask)
# MAE          : 116.4134 Kbps      MAE          : 23.0014 Kbps
# STD          : 399.713 Kbps       STD          : 73.4842 Kbps
# RATE RATIO   : 87.1713%           RATE RATIO   : 100.0279%
# OUTAGE RATE  : 11.0734%           OUTAGE RATE  : 0.0%

# BS1_LossEMD                       BS1_LossEMD (no outage mask)
# MAE          : 298.4547 Kbps      MAE          : 112.0663 Kbps
# STD          : 509.6826 Kbps      STD          : 174.9829 Kbps
# RATE RATIO   : 67.1105%           RATE RATIO   : 101.772%
# OUTAGE RATE  : 42.9304%           OUTAGE RATE  : 0.0%

# BS1_LossEO                        BS1_LossEO (no outage mask)
# MAE          : 272.9315 Kbps      MAE          : 46.7433 Kbps
# STD          : 569.4592 Kbps      STD          : 104.5873 Kbps
# RATE RATIO   : 69.9232%           RATE RATIO   : 101.1639%
# OUTAGE RATE  : 25.1183%           OUTAGE RATE  : 0.0%




