import torch
import pandas as pd

from wireless.csi.config import UE, PL, RB


def get_bs_data(path: str, bs_number: int):
    csi_bs = torch.tensor(pd.read_csv(path+f"csi_bs{bs_number}.csv").to_numpy())
    assert csi_bs.shape == (PL*UE, RB*5), csi_bs.shape

    csi_tgt = csi_bs.reshape(PL, UE, RB, 5).float()
    csi_src = csi_tgt[3:4, :, :, :].repeat(PL, 1, 1, 1).float()

    # transform i11 to sin and cos of azimuth
    i_i11 = 3
    def i11_to_azi(csi: torch.Tensor) -> torch.Tensor:
        i11 = csi[:, :, :, i_i11:i_i11+1]
        theta = 2*torch.pi * i11 / 24
        return torch.cat([theta.cos(), theta.sin()], dim=-1)
    azi_i11 = i11_to_azi(csi_src)

    pl = torch.arange(1, PL+1, 1).repeat_interleave(UE*RB, dim=0).reshape(PL, UE, RB, 1).float()
    rb = torch.arange(0, RB, 1).repeat(PL*UE).reshape(PL, UE, RB, 1).float()

    ue = torch.tensor(pd.read_csv(path+"geo_ue.csv").to_numpy())
    ue = ue[None, :, None, :].repeat(PL, 1, RB, 1)
    bs = torch.tensor(pd.read_csv(path+"geo_bs.csv").to_numpy())
    dxyz = ue.sub(bs[bs_number-1, :]).float()
    r = dxyz.norm(dim=-1, keepdim=True)

    uxyz = dxyz.div(r + 1e-8)
    lr = r.log1p()
    lr = (lr - lr.mean()) / (lr.std() + 1e-8)  # standardized

    data = torch.cat([csi_src, csi_tgt, pl, rb, azi_i11, uxyz, lr], dim=-1)
    return data

# (5) csi_src : ri, cqi1, cqi2, i11, i13  [0,1,2,3,4]
# (5) csi_tgt : ri, cqi1, cqi2, i11, i13  [5,6,7,8,9]
# (1) pl      : pl                        [10]
# (1) rb      : rb                        [11]
# (2) azi_i11 : cos, sin                  [12,13]
# (2) dxy     : dx, dy                    [14,15]   # XXX deprecated but still included in stored data
# (3) uxyz    : ux, uy, uz                [16,17,18]
# (1) lr      : lr                        [19]
# (2) azi     : cos, sin                  [20,21]   # XXX deprecated but still included in stored data

# vv

# (5) csi_src : ri, cqi1, cqi2, i11, i13  [0,1,2,3,4]
# (5) csi_tgt : ri, cqi1, cqi2, i11, i13  [5,6,7,8,9]
# (1) pl      : pl                        [10]
# (1) rb      : rb                        [11]
# (2) azi_i11 : cos, sin                  [12,13]
# (3) uxyz    : ux, uy, uz                [14,15,16]
# (1) lr      : lr                        [17]


# NOTE only rerun this if data has changed fundamentally, (e.g. new feature or similar)

if __name__=="__main__":
    path = "./data/by_bs/"
    for bs_n in range(1, 5+1):
        data_bs = get_bs_data(path, bs_n)
        break
        # print(f"Data shape: {data_bs.shape}")
        # print("Stored at:", path+f"data_bs{bs_n}")
        # torch.save(obj=data_bs, f=path+f"data_bs{bs_n}")

