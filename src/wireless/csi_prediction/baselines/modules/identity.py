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

