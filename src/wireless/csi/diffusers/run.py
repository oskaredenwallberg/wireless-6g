# import torch
# import torch.nn as nn
# import matplotlib.pyplot as plt
# import seaborn as sns
# import pandas as pd
# from torch.utils.data import TensorDataset, Subset, DataLoader

# from modules.diffusion import CategoricalDiffusionModel
# from modules.data import get_data_by_bs, to_dataloaders
# from modules.metrics import combine_pmi, head_accuracy, head_mae
# from modules.training import train

# # csi_1w = torch.tensor(pd.read_csv("../../data/by_pl/csi_1w.csv").to_numpy())
# # csi_2w = torch.tensor(pd.read_csv("../../data/by_pl/csi_2w.csv").to_numpy())
# # csi_3w = torch.tensor(pd.read_csv("../../data/by_pl/csi_3w.csv").to_numpy())
# # csi_4w = torch.tensor(pd.read_csv("../../data/by_pl/csi_4w.csv").to_numpy())
# # csi_5w = torch.tensor(pd.read_csv("../../data/by_pl/csi_5w.csv").to_numpy())
# # csi_6w = torch.tensor(pd.read_csv("../../data/by_pl/csi_6w.csv").to_numpy())
# # csi_7w = torch.tensor(pd.read_csv("../../data/by_pl/csi_7w.csv").to_numpy())
# # csi_8w = torch.tensor(pd.read_csv("../../data/by_pl/csi_8w.csv").to_numpy())
# # csi_9w = torch.tensor(pd.read_csv("../../data/by_pl/csi_9w.csv").to_numpy())
# # csi_10w = torch.tensor(pd.read_csv("../../data/by_pl/csi_10w.csv").to_numpy())

# # csi_1w.shape

# # csi1p  = csi_1w.split(11000, dim=0)
# # csi2p  = csi_2w.split(11000, dim=0)
# # csi3p  = csi_3w.split(11000, dim=0)
# # csi4p  = csi_4w.split(11000, dim=0)
# # csi5p  = csi_5w.split(11000, dim=0)
# # csi6p  = csi_6w.split(11000, dim=0)
# # csi7p  = csi_7w.split(11000, dim=0)
# # csi8p  = csi_8w.split(11000, dim=0)
# # csi9p  = csi_9w.split(11000, dim=0)
# # csi10p = csi_10w.split(11000, dim=0)

# # bs1 = torch.cat([csi1p[0], csi2p[0], csi3p[0], csi4p[0], csi5p[0], csi6p[0], csi7p[0], csi8p[0], csi9p[0], csi10p[0]], dim=0)
# # bs2 = torch.cat([csi1p[1], csi2p[1], csi3p[1], csi4p[1], csi5p[1], csi6p[1], csi7p[1], csi8p[1], csi9p[1], csi10p[1]], dim=0)
# # bs3 = torch.cat([csi1p[2], csi2p[2], csi3p[2], csi4p[2], csi5p[2], csi6p[2], csi7p[2], csi8p[2], csi9p[2], csi10p[2]], dim=0)
# # bs4 = torch.cat([csi1p[3], csi2p[3], csi3p[3], csi4p[3], csi5p[3], csi6p[3], csi7p[3], csi8p[3], csi9p[3], csi10p[3]], dim=0)
# # bs5 = torch.cat([csi1p[4], csi2p[4], csi3p[4], csi4p[4], csi5p[4], csi6p[4], csi7p[4], csi8p[4], csi9p[4], csi10p[4]], dim=0)

# # bs1.shape

# seed = 8 # 2, 4, 8, 16, 32
# torch.manual_seed(seed)  # NOTE requires full rerun to be deterministic

# bs_number = 5  # knob to change which bs to train on
# subset_size = None # 110_000

# batch_size = 4096
# epochs = 200

# patience = 5

# vocabulary = [4,16,16,24,5]
# beta_range = [0.05, 0.20]
# embed_dim = 128
# condition_dim = 32
# T = 20
# time_dim = 32
# hidden_dim = 128
# num_blocks = 4
# dtype = torch.float32
# device = "cuda" if torch.cuda.is_available() else "cpu" # NOTE mps instead of cuda on mac
# val_ratio = 1/11
# learning_rate = 1e-3

# model = CategoricalDiffusionModel(
#     embed_dim=embed_dim,
#     T=T,
#     time_dim=time_dim,
#     condition_dim=condition_dim,
#     hidden_dim=hidden_dim,
#     beta_range=beta_range,
#     num_blocks=num_blocks,
#     vocabulary=vocabulary,
#     dtype=dtype,
# )

# optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

# parameter_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
# parameter_count


# train_dataloader, val_dataloader, trn_index, val_index = to_dataloaders(
#     csi_src,
#     csi_tgt,
#     *conditions,
#     batch_size,
#     val_ratio,
#     subset_size,  # NOTE Using subset of data atm.
# )

# for csi_s, csi_t, *conditions in train_dataloader:
#     pl, rb, bs, ue = conditions
#     print(csi_s.shape, csi_t.shape, pl.shape, rb.shape, bs.shape, ue.shape)
#     print(pl.min(), pl.max())
#     print(rb.min(), rb.max())
#     print(bs.min(), bs.max())
#     print(ue.min(), ue.max())
#     break

# for csi_s, csi_t, *conditions in val_dataloader:
#     pl, rb, bs, ue = conditions
#     print(csi_s.shape, csi_t.shape, pl.shape, rb.shape, bs.shape, ue.shape)
#     print(pl.min(), pl.max())
#     print(rb.min(), rb.max())
#     print(bs.min(), bs.max())
#     print(ue.min(), ue.max())
#     break

# print(trn_index, trn_index.shape)
# print(val_index, val_index.shape)


# # By BS
# csi_src, csi_tgt, *conditions = get_data_by_bs(path="../../data/by_bs/", bs_number=bs_number)
# csi_src: torch.Tensor
# csi_tgt: torch.Tensor
# conditions: list[torch.Tensor]

# # tensor([6494571, 9250846, 8851841,  ..., 4057095, 2600958, 5336570]) torch.Size([10000000])
# # tensor([3259287, 7266295, 3071158,  ..., 9951414, 8279371, 1267411]) torch.Size([1000000])

# bs_number

# # path = "../../results/session3-100%/"

# # history = train(
# #     model=model,
# #     train_dataloader=train_dataloader,
# #     val_dataloader=val_dataloader,
# #     optimizer=optimizer,
# #     device=device,
# #     epochs=epochs,
# #     path=path,
# #     bs_number=bs_number,
# # )

# # history

# from tqdm import tqdm
# # torch.save(model.state_dict(), './statedicts/S3-BS5-100%.pth')

# model_ = CategoricalDiffusionModel(
#     embed_dim=embed_dim,
#     T=T,
#     time_dim=time_dim,
#     condition_dim=condition_dim,
#     hidden_dim=hidden_dim,
#     beta_range=beta_range,
#     num_blocks=num_blocks,
#     vocabulary=vocabulary,
#     dtype=dtype,
# )

# state_dict = torch.load('../../results/UE10000/CVFold3/state_dicts/bs5.pth', weights_only=True)
# model_.load_state_dict(state_dict)

# model_.to(device)
# model_.eval()

# n_batches = 0
# running_accs = torch.zeros(6, dtype=torch.float32, device=device)
# running_maes = torch.zeros(6, dtype=torch.float32, device=device)

# for csi_src, csi_tgt, pl, rb, bs, ue in tqdm(val_dataloader):
#     csi_src: torch.Tensor
#     csi_tgt: torch.Tensor
#     csi_src = csi_src.to(device).long()
#     csi_tgt = csi_tgt.to(device).long()
#     pl: torch.Tensor = pl.to(device)
#     rb: torch.Tensor = rb.to(device)
#     bs: torch.Tensor = bs.to(device)
#     ue: torch.Tensor = ue.to(device)

#     condition_emb = model_.condition_encoder.forward(csi_src, pl, rb, bs, ue)
#     csi_prd = model_.sampler.sample(condition_emb)
    
#     csi_prd = torch.cat([csi_prd, combine_pmi(csi_prd)[:,-1].unsqueeze(1)], dim=1)
#     csi_tgt = torch.cat([csi_tgt, combine_pmi(csi_tgt)[:,-1].unsqueeze(1)], dim=1)

#     running_accs += head_accuracy(csi_prd, csi_tgt)
#     running_maes += head_mae(csi_prd, csi_tgt)
#     n_batches += 1

# mean_accs = (running_accs / n_batches).tolist()
# mean_maes = (running_maes / n_batches).tolist()

# # [95.61, 70.81, 82.1, 60.8, 88.48, 60.25]
# # [1.46, 3.02, 2.27, 11.3, 4.58, 6.97]

# # Baseline MAE
# #       RI      CQI1    CQI2    PMIi11  PMIi13  PMI
# # BS1  [0.0706, 0.0825, 0.1115, 0.1851, 0.1678, 0.1284]
# # BS2  [0.0722, 0.0874, 0.0965, 0.1591, 0.1506, 0.1037]
# # BS3  [0.0566, 0.0853, 0.0766, 0.1984, 0.1097, 0.1164]
# # BS4  [0.0459, 0.0779, 0.0714, 0.1447, 0.1034, 0.0964]
# # BS5  [0.0691, 0.0833, 0.0982, 0.1784, 0.1340, 0.1215]

# # Baseline Accuracy
# #       RI      CQI1    CQI2    PMIi11  PMIi13  PMI
# # BS1  [0.7895, 0.3685, 0.6243, 0.4623, 0.7447, 0.4441]
# # BS2  [0.7857, 0.3168, 0.6513, 0.4910, 0.7606, 0.4694]
# # BS3  [0.8328, 0.2819, 0.5849, 0.4883, 0.7935, 0.4778]
# # BS4  [0.8641, 0.3585, 0.6459, 0.5037, 0.8056, 0.4937]
# # BS5  [0.7962, 0.3222, 0.5377, 0.4322, 0.7538, 0.4223]

# def baseline_mae(csi_src: torch.Tensor, csi_tgt: torch.Tensor) -> list:
#     return csi_src.sub(csi_tgt).abs().mean(dim=0).tolist()

# def baseline_accuracy(csi_src: torch.Tensor, csi_tgt: torch.Tensor) -> torch.Tensor:
#     return csi_src.eq(csi_tgt).float().mean(dim=0).tolist()

# # for bs_number in range(1,5+1):
# #     csi_src, csi_tgt, *conditions = get_data_by_bs("../../data/by_bs/", bs_number)
# #     csi_src = torch.cat([csi_src, combine_pmi(csi_src)[:,-1].unsqueeze(1)], dim=1)
# #     csi_tgt = torch.cat([csi_tgt, combine_pmi(csi_tgt)[:,-1].unsqueeze(1)], dim=1)
# #     mae = head_mae(csi_src.float(), csi_tgt.float()).tolist()
# #     # mae = baseline_mae(csi_src.float(), csi_tgt.float())
# #     print([round(m, ndigits=4) for m in mae])

# # for bs_number in range(1,5+1):
# #     csi_src, csi_tgt, *conditions = get_data_by_bs("../../data/by_bs/", bs_number)
# #     csi_src = torch.cat([csi_src, combine_pmi(csi_src)[:,-1].unsqueeze(1)], dim=1)
# #     csi_tgt = torch.cat([csi_tgt, combine_pmi(csi_tgt)[:,-1].unsqueeze(1)], dim=1)
# #     acc = head_accuracy(csi_src.float(), csi_tgt.float()).tolist()
# #     # acc = baseline_accuracy(csi_src, csi_tgt)
# #     print([round(a, ndigits=4) for a in acc])

# # BS1                                  RI      CQI1    CQI2    PMIi11  PMIi13  PMI.                               RI      CQI1    CQI2    PMIi11  PMIi13  PMI
# #                                      000.79% 001.96% 001.66% 009.18% 002.79% 005.01%                            000.75% 001.99% 001.71% 010.05% 002.64% 005.09%
# # Epoch 100  -  T: Loss 0.3278, MAEs: [0.0079, 0.0196, 0.0166, 0.0918, 0.0279, 0.0501]  -  V: Loss 0.3401, MAEs: [0.0075, 0.0199, 0.0171, 0.1005, 0.0264, 0.0509]
# # Epoch 200  -  T: Loss 0.2878, MAEs: [0.0067, 0.0171, 0.0144, 0.0860, 0.0241, 0.0458]  -  V: Loss 0.3211, MAEs: [0.0075, 0.0179, 0.0164, 0.0975, 0.0267, 0.0503]

# # BS2                                  RI      CQI1    CQI2    PMIi11  PMIi13  PMI.                               RI      CQI1    CQI2    PMIi11  PMIi13  PMI
# #                                      001.30% 002.18% 001.74% 008.04% 003.31% 004.57%                            001.46% 002.22% 001.90% 008.25% 003.72% 004.88%
# # Epoch 100  -  T: Loss 0.3507, MAEs: [0.0130, 0.0218, 0.0174, 0.0804, 0.0331, 0.0457]  -  V: Loss 0.3651, MAEs: [0.0146, 0.0222, 0.0190, 0.0825, 0.0372, 0.0488]
# # Epoch 200  -  T: Loss 0.3029, MAEs: [0.0106, 0.0188, 0.0149, 0.0744, 0.0286, 0.0415]  -  V: Loss 0.3410, MAEs: [0.0131, 0.0206, 0.0178, 0.0794, 0.0351, 0.0466]

# # BS3                                  RI      CQI1    CQI2    PMIi11  PMIi13  PMI.                               RI      CQI1    CQI2    PMIi11  PMIi13  PMI
# #                                      001.04% 002.01% 001.74% 010.53% 002.84% 005.63%                            001.19% 002.03% 001.75% 011.09% 003.17% 006.00%
# # Epoch 100  -  T: Loss 0.3525, MAEs: [0.0104, 0.0201, 0.0174, 0.1053, 0.0284, 0.0563]  -  V: Loss 0.3698, MAEs: [0.0119, 0.0203, 0.0175, 0.1109, 0.0317, 0.0600]
# # Epoch 200  -  T: Loss 0.3066, MAEs: [0.0086, 0.0170, 0.0148, 0.1006, 0.0250, 0.0528]  -  V: Loss 0.3393, MAEs: [0.0105, 0.0184, 0.0164, 0.1089, 0.0285, 0.0570]

 

# # Training Metrics
# # * Time
# # * Accuracy
# # * MAE
# # * Loss
# # * Confidence

# # Model Metrics
# # * FLOPs
# # * Param Count

# # These are the baselines to beat on a grouping around Power Level. 
# # PL1  [0.6186, 0.2033, 0.5539, 0.3599, 0.6212]
# # PL2  [0.7540, 0.1829, 0.5572, 0.4133, 0.7174]
# # PL3  [0.8737, 0.3851, 0.6557, 0.4576, 0.8028]
# # PL4  [1.0000, 1.0000, 1.0000, 1.0000, 1.0000]
# # PL5  [0.9015, 0.4609, 0.6814, 0.4656, 0.8226]
# # PL6  [0.8595, 0.2696, 0.5768, 0.4519, 0.7942]
# # PL7  [0.8255, 0.2186, 0.5384, 0.4349, 0.7691]
# # PL8  [0.7936, 0.1996, 0.5198, 0.4262, 0.7500]
# # PL9  [0.7671, 0.1896, 0.5090, 0.4132, 0.7331]
# # PL10 [0.7435, 0.1863, 0.4963, 0.3322, 0.7063]

# # for i, csi in enumerate([csi_1w, csi_2w, csi_3w, csi_4w, csi_5w, csi_6w, csi_7w, csi_8w, csi_9w, csi_10w]):
# #     acc_bl = baseline_accuracy(csi_4w, csi)
# #     print(i+1, [round(a, ndigits=4) for a in acc_bl.tolist()])