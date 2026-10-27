import pandas as pd
from typing import Literal

from wireless.csi_prediction.config import mae_fields, acc_fields
from wireless.csi_prediction.transformers.modules.data import read_results

### MAE/Accuracy (mean ± std) vs. BS
df_bs = read_results(models=[f"BS{n}" for n in range(1, 6)], split="tst")
df_grp = df_bs.groupby("model")

df_mae_u = df_grp[mae_fields].mean() * 100
df_mae_s = df_grp[mae_fields].std()  * 100
print(df_mae_u)
print(df_mae_s)

df_acc_u = df_grp[acc_fields].mean() * 100
df_acc_s = df_grp[acc_fields].std()  * 100
print(df_acc_u)
print(df_acc_s)



### MAE (mean ± std) vs. model size
df_blocks = read_results(models=["BS1"] + [f"BS1_{n}Blocks" for n in range(2, 7)], split="tst")
df_grp = df_blocks.groupby("model")

df_mae_u = df_grp[mae_fields].mean() * 100
df_mae_s = df_grp[mae_fields].std()  * 100
print(df_mae_u.round(3))
print(df_mae_s.round(3))



# NMAE (mean ± std) for a single model
df_model = read_results(models=["BS1_trn_val_BS2_tst"], split="tst")
df_grp = df_model.groupby("model")

df_mae_u = df_grp[mae_fields].mean() * 100
df_mae_s = df_grp[mae_fields].std()  * 100
print(df_mae_u)
print(df_mae_s)
