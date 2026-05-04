import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import pandas as pd
from ...csi_prediction.transformers.modules.model import TransformerEncoderCSI100


def users_matrix(n_users: int) -> torch.Tensor:
    idx = torch.arange(n_users).unsqueeze(0).expand((5, n_users))
    # rb is just current column of user
    # bs is just row
    return None

def power_matrix(n_users: int, tot_p: int) -> torch.Tensor:
    b = tot_p // n_users
    r = tot_p % n_users
    power = torch.full((5, n_users), b)
    power[:, :r] = power[:, :r] + 1
    power = power.clamp(0, 10)
    return power  # NOTE may have to pad (5x100)

def state_matrices(n_users: int = 100, tot_p: int = 400) -> torch.Tensor:
    # Two 5 x N matricies, P and U
    U = users_matrix(n_users)
    P = power_matrix(n_users, tot_p)
    return U, P


def predict_ri_cqi1_cqi2(
        model: TransformerEncoderCSI100,
        statedicts : list,
        data: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bs_csi = []
    for i, statedict in enumerate(statedicts):
        model.load_state_dict(statedict)
        csi, cond = data[i].unsqueeze(0).split([5, 12], dim=-1)
        logits = model(csi, cond)
        bs_csi.append(torch.cat([l.argmax(dim=-1) for l in logits], dim=0).T)
    csi_prd = torch.stack(bs_csi, dim=0)  # 5BS x 100RB x 5CSI-Fields

    ri, cqi1, cqi2 = csi_prd[:,:,:3].unbind(dim=-1)
    return ri, cqi1, cqi2



def main():
    # for n in [10, 20, 30]:#50, 51, 75, 84, 93, 100]:
    #     users, power = state_matrices(n_users=n)
    #     print(power, power.shape, power.sum(dim=1))
    #     print(users, users.shape)
    #     print()
    pass



if __name__=="__main__":
    main()




# def allocate_int_capped(z, total=400, cap=10):
#     """
#     Integer apportionment with per-item cap.
#     Returns int64 vector x with 0<=x[i]<=cap and x.sum()==total.
#     """
#     z = z.float()                         # scores (any real numbers)
#     # n = z.shape[-1]
#     w = torch.softmax(z, dim=-1)          # nonnegative weights, sum to 1
#     q = total * w                         # desired continuous watts
#     q_cap = torch.clamp(q, max=float(cap))
#     base = torch.floor(q_cap).to(torch.long)      # int part
#     R = int(total - int(base.sum().item()))       # remaining watts
#     rem_cap = (cap - base).to(torch.long)         # remaining capacity per item

#     while R > 0:
#         mask = rem_cap > 0                           # bool
#         if not mask.any():
#             break
#         # renormalize weights over eligible items
#         w_masked = (w * mask) / (w[mask].sum() + 1e-12)

#         # proportional first pass (integers, capped)
#         add_cont = (R * w_masked).float()
#         add_int = torch.minimum(torch.floor(add_cont),
#                                 rem_cap.float()).to(torch.long)

#         added = int(add_int.sum().item())
#         base = base + add_int
#         rem_cap = rem_cap - add_int
#         R -= added
#         if R == 0:
#             break

#         # largest remainders (at most one per eligible item)
#         frac = (add_cont - torch.floor(add_cont))
#         frac = frac * mask.float()                  # zero out ineligible
#         k = min(R, int(mask.sum().item()))
#         if k > 0:
#             idx = torch.topk(frac, k).indices
#             inc = torch.zeros_like(base, dtype=torch.long)
#             inc[idx] = 1
#             inc = torch.minimum(inc, rem_cap)       # respect caps
#             base = base + inc
#             rem_cap = rem_cap - inc
#             R -= int(inc.sum().item())

#     return base  # int64, sum==total, each in [0, cap]

# # Example
# z = torch.randn(100)
# x = allocate_int_capped(z, total=400, cap=10)
# print(x.dtype, x.sum().item(), x.min().item(), x.max().item())