import torch
from wireless.csi.config import K

#########################  POWER ALLOCATION  ##########################

# Assume RI is correct
# maximum PHY-layer transmission rate - Report in paper on CSI
RATE_LOOKUP = torch.tensor([
    0, 20.064, 30.888, 49.632, 79.464, 115.632, 
    155.232, 194.832, 252.912, 317.856, 360.360, 
    438.768, 514.800, 597.168, 675.576, 733.392,
], dtype=torch.float32).mul(10 * 100)

def _rate(ri: torch.Tensor, cqi: torch.Tensor) -> torch.Tensor:
    assert (1 <=  ri.min()) & ( ri.max() <=  4), ( ri.min(),  ri.max())
    assert (0 <= cqi.min()) & (cqi.max() <= 15), (cqi.min(), cqi.max())
    assert ri.shape == cqi.shape, (ri.shape, cqi.shape)
    lookup = RATE_LOOKUP.to(cqi.device)
    return ri * lookup[cqi]

def rate_total(csi: torch.Tensor) -> torch.Tensor:
    assert csi.size(-1) == K, csi.shape
    shape = csi.shape[:-1]
    csi = csi.reshape(-1, K).to(torch.long)
    ri, cqi1, cqi2, _, _ = csi.split(1, dim=1)
    ri = ri+1  # shift to 1..4 from 0..3
    assert (1 <=  ri.min()) and ( ri.max() <=  4), ( ri.min(),  ri.max())
    assert (0 <= cqi1.min()) and (cqi1.max() <= 15), (cqi1.min(), cqi1.max())
    assert (0 <= cqi2.min()) and (cqi2.max() <= 15), (cqi2.min(), cqi2.max())
    assert ri.shape == cqi1.shape == cqi2.shape, (ri.shape, cqi1.shape, cqi2.shape)
    ones = torch.ones_like(ri)
    cw1 = _rate(ones, cqi1)
    cw2 = _rate(ones, cqi2)

    total_rate = torch.zeros_like(ri, device=ri.device, dtype=torch.float)
    total_rate[ri==1] =   cw1[ri==1]
    total_rate[ri==2] =   cw1[ri==2] +   cw2[ri==2]
    total_rate[ri==3] =   cw1[ri==3] + 2*cw2[ri==3]
    total_rate[ri==4] = 2*cw1[ri==4] + 2*cw2[ri==4]

    total_rate = total_rate.reshape(shape)
    return total_rate

def rate_delta():
    ...

def rate_delta2():
    ...

# rates_u = rates.mean(dim=1).T
# rates_s = rates.std(dim=1).T

# d_rates = rates[1:10, :, :] - rates[0:9, :, :]
# d_rates_u = d_rates.mean(dim=1).T
# d_rates_s = d_rates.std(dim=1).T

# d2_rates = d_rates[1:9] - d_rates[0:8]
# d2_rates_u = d2_rates.mean(dim=1).T
# d2_rates_s = d2_rates.std(dim=1).T

# rates_u.shape, d_rates_u.shape, d2_rates_u.shape


def overestimate_mask(csi_prd: torch.Tensor, csi_tgt: torch.Tensor) -> torch.Tensor:
    assert csi_prd.size(-1) == K
    assert csi_prd.shape == csi_tgt.shape

    ri_prd, cqi1_prd, cqi2_prd, _, _ = csi_prd.split(1, dim=1)
    ri_tgt, cqi1_tgt, cqi2_tgt, _, _ = csi_tgt.split(1, dim=1)

    mask = ri_prd > ri_tgt
    mask |= cqi1_prd > cqi1_tgt

    # only penalize cqi2 if second codeword is relevant
    mask |= (ri_tgt >= 1) & (cqi2_prd > cqi2_tgt)   # ri in [0..3]

    return mask



## NOTE implement as metric to get from the sampled UE
# rates = rate_total(csi_tgt.reshape(PL*UE*RB, K)).reshape(PL, UE, RB)
# rates /= 1e6  # expressed in millions
# rates_u = rates.mean(dim=1).T
# rates_s = rates.std(dim=1).T

# d_rates = rates[1:10, :, :] - rates[0:9, :, :]
# d_rates_u = d_rates.mean(dim=1).T
# d_rates_s = d_rates.std(dim=1).T

# d2_rates = d_rates[1:9] - d_rates[0:8]
# d2_rates_u = d2_rates.mean(dim=1).T
# d2_rates_s = d2_rates.std(dim=1).T
# rates_u.shape, d_rates_u.shape, d2_rates_u.shape
