import pandas as pd
from typing import Literal

mae_fields = ["mae_ri", "mae_cqi1", "mae_cqi2", "mae_pmi"]
acc_fields = ["acc_ri", "acc_cqi1", "acc_cqi2", "acc_pmi"]

def read_results(models: list[str], split: Literal["trn", "val", "tst"]) -> pd.DataFrame:
    data = []
    for name in models:
        for n in range(1, 6):
            df = pd.read_csv(f"./results/pdct/{name}/{split}{n}.csv")
            df["model"] = name
            data.append(df)
    return pd.concat(data, axis=0).reset_index(drop=True)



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
print(df_mae_u)
print(df_mae_s)



# NMAE (mean ± std) for a single model
df_model = read_results(models=["BS1_FiLM_FNN"], split="tst")
df_grp = df_model.groupby("model")

df_mae_u = df_grp[mae_fields].mean() * 100
df_mae_s = df_grp[mae_fields].std()  * 100
print(df_mae_u)
print(df_mae_s)
