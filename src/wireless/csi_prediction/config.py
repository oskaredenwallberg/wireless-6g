random_seeds = [  2,  4,  8, 16, 32]
UE = 11000
PL = 10
RB = 100

# data params
batch_size = 512
n_conditions = 8 # NOTE should be 12 here, for the old 22 feature datasets
# col_split = [5, 5, n_conditions]   # src, tgt, cnd
# row_split = [90000, 10000, 10000]  # 110000 total
split_feature = [5, 5, n_conditions] # src, tgt, cnd
split_ue = [9000, 1000, 1000]  # 11,000 user equipments (UEs) in total


# PDCT specifics:
# model params
embed_dim = 384
n_attn_heads = 4
n_blocks = 1
T = RB  # num tokens
K = 5   # num fields
H = n_attn_heads
field_dims = [4, 16, 16, 24, 5]
dropout = 0.25

# training params
epochs = 400
warmup = 200  # num epochs before learning-rate scheduler becomes active
patience = None
weight_decay = 1e-2  # l2 norm causing weight decay - regularisation
learning_rate = 1e-3
t_0 = 10
t_mult = 1
eta_min = 1e-4

# PCE params
tau  = [0.4,   0.7,   0.7,   0.9,  0.4  ]
wrap = [False, False, False, True, False]

# Eval fields
mae_fields = ["mae_ri", "mae_cqi1", "mae_cqi2", "mae_pmi"]
acc_fields = ["acc_ri", "acc_cqi1", "acc_cqi2", "acc_pmi"]
