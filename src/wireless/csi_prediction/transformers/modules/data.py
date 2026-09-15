import torch
import pandas as pd

from typing import Literal
from torch.utils.data import TensorDataset, DataLoader
Tensor = torch.Tensor

from wireless.csi_prediction.config import split_feature, PL


def azi_to_i11(azi: torch.Tensor):
    cos, sin = azi.split(1, dim=1)
    theta = torch.atan2(sin, cos)
    theta = torch.remainder(theta + 2*torch.pi, 2*torch.pi)
    i11 = 24.0 * theta / (2*torch.pi)
    i11 = torch.remainder(i11.round().long(), 24)  # nearest bin 0..23
    return i11.long()


def randperm_rb_group(data: torch.Tensor):
    assert data.ndim == 4
    pl, ue, rb, c = data.shape
    data = data.reshape(pl*ue, rb, c)

    for i in range(rb):
        randperm = torch.randperm(pl*ue)
        data[:, i, :] = data[randperm, i, :]
    
    return data.reshape(pl, ue, rb, c)


def reshape_n_tokens(t: Tensor, n_tokens):
    assert t.ndim == 2, t.ndim
    n, d = t.shape
    return t.reshape(n//n_tokens, n_tokens, d)


def to_dataloader(
        data : Tensor,
        batch_size : int,
    ) -> DataLoader:
    F = data.size(-1)  # num features
    assert data.ndim == 3, data.ndim
    assert sum(split_feature) == F, (sum(split_feature), data.shape)
    components = data.split(split_feature, dim=-1)
    ds = TensorDataset(*components)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, drop_last=False)
    return dl


# drop a power level from tensor dataset (e.g. trn and val)
# used for power hold-out experiment
def drop_power(
        data: Tensor,
        power: int,
    ) -> Tensor:
    assert data.ndim == 4, data.ndim
    assert data.size(0) == PL, data.shape
    assert 1 <= power <= PL, power

    mask = torch.arange(1,PL+1) != power
    return data[mask]


# This methods uses the fundamental input data to form the
# preprocessed form of the input data to the TECSI100 model.
def preprocess(
        csi : torch.Tensor,
        pl : torch.Tensor,
        rb : torch.Tensor,
        geo : torch.Tensor,
        device : torch.device
    ) -> torch.Tensor:
    # transform i11 to sin and cos of azimuth
    i11_i = 3
    def i11_to_azi(csi: torch.Tensor) -> torch.Tensor:
        i11 = csi[:, i11_i:i11_i+1]
        theta = 2*torch.pi * i11 / 24
        return torch.cat([theta.cos(), theta.sin()], dim=-1)
    azi_i11 = i11_to_azi(csi)

    bs, ue = geo.split([3,3], dim=1)
    dxyz = ue - bs
    dx, dy, _ = dxyz.split([1,1,1], dim=1)
    r = dxyz.norm(dim=-1, keepdim=True)
    theta = torch.atan2(dy, dx)

    uxyz = dxyz.div(r + 1e-8)
    lr = r.log1p()
    lr = (lr - lr.mean()) / (lr.std() + 1e-8)  # standardized
    azi = torch.cat([theta.cos(), theta.sin()], dim=-1)

    data = torch.cat([
        csi,
        pl, rb, azi_i11, dx, dy, uxyz, lr, azi  # conditions
    ], dim=1)

    data = data.reshape(5, 100, data.size(-1)).to(torch.float32).to(device)
    return data


#================================ Experiments =====================================#

# Used when plotting and computing prediction stats
def read_results(models: list[str], split: Literal["trn", "val", "tst"]) -> pd.DataFrame:
    data = []
    folds = range(1, 6)
    for name in models:
        for cv in folds:
            df = pd.read_csv(f"./results/pdct/{name}/{split}{cv}.csv")
            df["model"] = name
            data.append(df)
    return pd.concat(data, axis=0).reset_index(drop=True)

# def read_results_by_power(models: list[str], metric: Literal["mean", "std"]) -> pd.DataFrame:
#     data = []
#     for name in models:
#         df = pd.read_csv(f"./results/pdct/{name}/{metric}1.csv")
#         df["model"] = name
#         data.append(df)
#     return pd.concat(data, axis=0).reset_index(drop=True)




# def to_dataloaders(
#         data : Tensor,
#         row_split : list[int],
#         col_split : list[int],
#         batch_size : int,
#     ) -> tuple[DataLoader, DataLoader, DataLoader]:
#     # XXX to become deprecated, new: split by ue -> randperm rb -> dataloaders
#     """
#     Combine tensors to a dataset and wrap with a dataloader. 
#     dataset : csi_src, csi_tgt, conditions
#     conditions : pl, rb, bs, ue
#     """
#     M = data.size( 0)
#     N = data.size(-1)
    
#     index = torch.arange(M)
#     assert sum(row_split) == M, (sum(row_split), data.shape)
#     assert sum(col_split) == N, (sum(col_split), data.shape)

#     components = data.split(col_split, dim=-1)
#     ds = TensorDataset(*components)
#     itrn, ival, itst = index.split(row_split, dim=0)
#     ds_trn, ds_val, ds_tst = Subset(ds, itrn), Subset(ds, ival), Subset(ds, itst)
#     assert len(ds_trn) == row_split[0], len(ds_trn)
#     assert len(ds_val) == row_split[1], len(ds_val)
#     assert len(ds_tst) == row_split[2], len(ds_tst)

#     dl_trn = DataLoader(ds_trn, batch_size=batch_size, shuffle=False, drop_last=False)
#     dl_val = DataLoader(ds_val, batch_size=batch_size, shuffle=False, drop_last=False)
#     dl_tst = DataLoader(ds_tst, batch_size=batch_size, shuffle=False, drop_last=False)

#     return dl_trn, dl_val, dl_tst


# def get_data_by_bs(
#         path : str, 
#         bs_number : int,
#         shuffle : bool,
#     ) -> tuple[torch.Tensor]:
#     """
#     Reshape CSI data from [110_000, 500] to [11_000_000, 5]
#     Originally:
#     - dim 0 is 11_000 ue_geo x 10 pl (thus 110_000)
#     - dim 1 is 5 csi fields x 100 rb (thus 500)

#     Idea is to flatten out the rb along dim 0, split
#     into 100 pieces of 5 values along dim 1, then concat along dim 0.

#     That is how we get csi_tgt. csi_src is only section
#     of csi corresponding to pl 4 in csi_tgt. [330_000, 440_000]

#     Since we stacked each rb slice along dim 0, rb has
#     to be array of 0..99 repeat interleaved 110_000 times.

#     Within each rb section there are 10 power levels. Thus
#     pl has to be 1..10 repear interleaved 11_000 times and
#     then repeated 100 times for each rb section.

#     The bs tensor is just the same coordinates repeating for
#     the entire dim 0 axis.

#     The ue tensor is 11_000 geolocation, repeated 10 times for
#     each pl and 100 times for each rb, in total 1000 repeats.
#     """
#     n = 11_000_000

#     csi_bs = torch.tensor(pd.read_csv(path+f"csi_bs{bs_number}.csv").to_numpy())
#     assert csi_bs.shape == (110_000, 500), csi_bs.shape

#     # split into 10 parts, one for each pl
#     #   for each pl part, do the reshape into [X; 5]
#     #   then stack (cat) those reshaped parts (so pl stay together)
#     # for csi_src, pick out the pl 4 block from csi_tgt, repeat it 10 times, done.
#     csi_tgt = torch.cat([
#         torch.cat(part.split(5, dim=1), dim=0)  # splitting and concatenating RB (dim 1 to 0)
#         for part in csi_bs.split(11_000, dim=0) # splitting PL
#     ], dim=0).long() # concatenating (dim 0 to 0)
#     assert csi_tgt.shape == (n, 5), csi_tgt.shape

#     pl_src = 4
#     csi_src = csi_tgt[(pl_src-1)*1_100_000: pl_src*1_100_000].repeat(10, 1)
#     assert csi_src.shape == (n, 5), csi_src.shape  
    
#     # 100 RB (each 11_000 UE long) x 10 PL 
#     rb = torch.arange(0, 100, 1).unsqueeze(1).repeat_interleave(11_000, dim=0).repeat(10, 1).long()
#     assert rb.shape == (n, 1), rb.shape

#     # 10 PL (each 100 RB * 11_000 UE long)
#     pl = torch.arange(1, 10+1, 1).unsqueeze(1).repeat_interleave(1_100_000, dim=0).long()
#     assert pl.shape == (n, 1), pl.shape

#     bs = torch.tensor(pd.read_csv(path+"geo_bs.csv").to_numpy())
#     assert bs.shape == (5, 3), bs.shape
#     bs = bs[bs_number-1, :].repeat(n, 1).float()
#     assert bs.shape == (n, 3), bs.shape

#     ue = torch.tensor(pd.read_csv(path+"geo_ue.csv").to_numpy())
#     assert ue.shape == (11_000, 3), ue.shape
#     ue = ue.repeat(100*10, 1).float()
#     assert ue.shape == (n, 3), ue.shape

#     n = csi_src.size(0)
#     index = torch.arange(n)
#     if shuffle == True:
#         index = torch.randperm(n)
#         csi_src = csi_src[index]
#         csi_tgt = csi_tgt[index]
#         pl = pl[index]
#         rb = rb[index]
#         bs = bs[index]
#         ue = ue[index]

#     # print("csi_tgt", csi_tgt.shape)
#     # print("csi_src", csi_src.shape)
#     # print("pl", pl.shape)
#     # print("rb", rb.shape)
#     # print("bs", bs.shape)
#     # print("ue", ue.shape)

#     return csi_src, csi_tgt, pl, rb, bs, ue, index


# def i11_to_u(i11: torch.Tensor) -> torch.Tensor:
#     theta = 2 * torch.pi * i11 / 24
#     u = torch.stack([theta.cos(), theta.sin()], dim=1)
#     return u.float()
