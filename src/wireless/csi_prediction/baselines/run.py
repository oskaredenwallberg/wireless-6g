import torch

from wireless.csi_prediction.baselines.modules.neighbor import NearestNeighborCSI
from wireless.csi_prediction.baselines.modules.linear import LinearCSI

from wireless.csi_prediction.baselines.modules.utils import run_predictor_cv
from wireless.csi_prediction.transformers.scripts.rate import rate_stats


if __name__=="__main__":
    bs1 = torch.load("../../../../data/by_bs/bs1")  # [PL, UE, RB, F]
    bs1.shape

    lin = LinearCSI(gamma=1)
    nn = NearestNeighborCSI()
    nmae, src, tgt, prd = run_predictor_cv(nn, data_bs1=bs1, cv=5)
    nmae = nmae[:, [0,1,2,5]]  # [ri, cqi1, cqi2, i11, i13, pmi]

    print(nmae.mean(dim=0) * 100)
    print(nmae.std( dim=0) * 100)

    rate_stats(tgt[:, :5], prd[:, :5])


# 1-NN
# tensor([2.0140, 4.3734, 4.0558, 9.3539])  # mean
# tensor([0.0115, 0.0066, 0.0154, 0.0102])  # std

# tensor([[0.0201, 0.0437, 0.0404, 0.0935], # splits
#         [0.0201, 0.0437, 0.0405, 0.0936],
#         [0.0200, 0.0438, 0.0405, 0.0935],
#         [0.0204, 0.0439, 0.0407, 0.0936],
#         [0.0202, 0.0438, 0.0407, 0.0937]])

# 1-NN                              1-NN (no outage mask)
# MAE          : 242.0782 Kbps      MAE          : 61.5789 Kbps
# STD          : 510.1925 Kbps      STD          : 160.5767 Kbps
# RATE RATIO   : 73.3058%           RATE RATIO   : 100.0059%
# OUTAGE RATE  : 23.7977%           OUTAGE RATE  : 0.0%



# Lin
# tensor([ 5.3392,  7.0599, 12.8247, 13.9347])  # mean
# tensor([0.0107, 0.0066, 0.0071, 0.0083])      # std

# tensor([[0.0534, 0.0707, 0.1283, 0.1393],     # splits
#         [0.0533, 0.0706, 0.1283, 0.1394],
#         [0.0536, 0.0706, 0.1283, 0.1394],
#         [0.0533, 0.0706, 0.1281, 0.1392],
#         [0.0533, 0.0705, 0.1282, 0.1394]])

# Linear                            Linear (no outage mask)    
# MAE          : 342.7545 Kbps      MAE          : 120.7888 Kbps
# STD          : 524.5069 Kbps      STD          : 158.5545 Kbps
# RATE RATIO   : 62.2042%           RATE RATIO   : 90.4266%
# OUTAGE RATE  : 36.0732%           OUTAGE RATE  : 0.0%




# Ran directly inside modules/idendity.py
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
