import torch

SEED = 2  # default experimentation seed
seeds = [2, 4, 8, 16, 32]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

PL_4W = 3
BS = 5      # num base stations
PL = 10     # num power levels
UE = 11000  # num user equipment
RB = 100    # num resource blocks

K  = 5   # num csi fields, (RI, CQI1, CQI2, i11, i13)
F  = 18  # num features in dataset

MAX_BS_POWER = 400  # maximum of 400 W per BS

EPS = 1e-6

# slow loop
K_ITER = 1000  # rerun UE-BS assingment in slow loop every k iterations


DT_SIM   = 20
DT_MOB   = 200
DT_ASSOC = 1000
DT_PILOT = 20
DT_SCHED = 20
DT_ALLOC = 20

T_MOB   = DT_MOB   // DT_SIM
T_ASSOC = DT_ASSOC // DT_SIM
T_PILOT = DT_PILOT   // DT_SIM
T_SCHED = DT_SCHED // DT_SIM
T_ALLOC = DT_ALLOC // DT_SIM

# SLOW LOOP - edge controller
# every K ms:
#     coarse UE–BS rates
#           ↓
#     global BS assignment
#     + load balancing
#     + switching penalty

# FAST LOOP — each BS independently
# every scheduling interval:
#     associated UEs
#           ↓
#     subband CSI
#           ↓
#     PPO priorities
#           ↓
#     many-RB scheduling
#           ↓
#     PDCT
#           ↓
#     local power allocation


# """ Bro
# The comparison I would most want for the final paper is therefore not 
# merely PPO versus Round Robin. I would want a small-scale end-to-end/joint 
# PPO baseline, your decomposed PPO+exact-PA system, PF/Max-CQI/RR, 
# and—where tractable—a joint optimization oracle. Measure throughput, 
# QoS deficit, tail-user service, training stability/sample complexity, 
# parameter count, inference time, and the joint-optimality gap.
# """

# NOTE We derive coarse wideband and subband rate estimates by averaging the available per-RB reference-rate data.
# 3GPP standard is otherwise to report one wideband or subband CSI when can be translated to rate...

# Edge-controller and gNB schedulers both only see CSI-RS 4W CSI (reference CSI)
# PDCT decides what power is then applied when sending data, which is separate from CSI acquisition

# rate        [BS, UE, RB, PL]
# rate_4w     [BS, UE, RB]        @ 4 W
# rate_wb     [BS, UE]            @ 4 W
# rate_rb     [BS, UE, RB]        @ 4 W

# EDGE CONTROLLER
# Initialisation
# Slow loop:
# - [BS, UE] = [5, 500] of wideband rates

# BS1
# Fast loop:
# - [M, RB] = [M, 100] of subband rates

# BS2...

# NOTE how wideband and subband rates are computed: 
# rate: torch.Tensor = torch.load("../../../data/rate").to(device)
# rate_4w = rate[..., 3]

# rate_wb = rate_4w.mean(dim=2)  # [BS, UE]
# rate_sb = torch.stack([
#     rate_4w[..., i*8:(i+1)*8].mean(dim=2)
#     for i in range(13)], dim=2
# )  # [BS, UE, SB]

# torch.save(rate_wb, "../../../data/rate_wb")
# torch.save(rate_sb, "../../../data/rate_sb")
