import torch
from wireless.csi_prediction.transformers.modules.metrics import combine_pmi, head_mae, head_accuracy
from wireless.csi_prediction.transformers.scripts.rate import rate_stats

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

for bs_number in [1,]: #  2, 3, 4, 5,
    path_data  = f"./data/by_bs/bs{bs_number}"
    data_bs: torch.Tensor = torch.load(path_data).to(device)
    data_bs = data_bs.reshape(10*11_000*100, 22)
    csi_src, csi_tgt, _ = data_bs.split([5,5,12], dim=-1)
    csi_src = csi_src.long()
    csi_tgt = csi_tgt.long()
    csi_src = torch.cat([csi_src, combine_pmi(csi_src)], dim=1)
    csi_tgt = torch.cat([csi_tgt, combine_pmi(csi_tgt)], dim=1)
    metric = head_mae(csi_src.float(), csi_tgt.float()).tolist()
    # metric = head_accuracy(csi_src.float(), csi_tgt.float()).tolist()
    # print(bs_number, [round(m*100, ndigits=3) for m in metric])
    rate_stats(csi_tgt[:, :5], csi_src[:, :5])

# Identity MAE
#       RI      CQI1    CQI2    PMIi11  PMIi13  PMI
# BS1  [0.0706, 0.0825, 0.1115, 0.3061, 0.1678, 0.1249]
# BS2  [0.0722, 0.0874, 0.0965, 0.2618, 0.1506, 0.1008]
# BS3  [0.0566, 0.0853, 0.0766, 0.2943, 0.1097, 0.1132]
# BS4  [0.0459, 0.0779, 0.0714, 0.2704, 0.1034, 0.0938]
# BS5  [0.0691, 0.0833, 0.0982, 0.3131, 0.1340, 0.1182]

# Identity                          Identity (no outage mask)
# MAE          : 350.655 Kbps       MAE          : 135.5145 Kbps
# STD          : 542.3884 Kbps      STD          : 211.0665 Kbps
# RATE RATIO   : 61.3375%           RATE RATIO   : 96.1607%
# OUTAGE RATE  : 37.5237%           OUTAGE RATE  : 0.0%


# Identity Accuracy
#       RI      CQI1    CQI2    PMIi11  PMIi13  PMI
# BS1  [0.7895, 0.3685, 0.6243, 0.4623, 0.7447, 0.4441]
# BS2  [0.7857, 0.3168, 0.6513, 0.4910, 0.7606, 0.4694]
# BS3  [0.8328, 0.2819, 0.5849, 0.4883, 0.7935, 0.4778]
# BS4  [0.8641, 0.3585, 0.6459, 0.5037, 0.8056, 0.4937]
# BS5  [0.7962, 0.3222, 0.5377, 0.4322, 0.7538, 0.4223]
