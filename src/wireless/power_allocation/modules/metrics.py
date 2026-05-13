import torch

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
    lookup = RATE_LOOKUP.to(ri.device)
    return ri * lookup[cqi]

def rate_total(ri: torch.Tensor, cqi1: torch.Tensor, cqi2: torch.Tensor) -> torch.Tensor:
    ri_ = ri+1  # shift to 1..4 from 0..3
    assert (1 <=  ri_.min()) and ( ri_.max() <=  4), ( ri_.min(),  ri_.max())
    assert (0 <= cqi1.min()) and (cqi1.max() <= 15), (cqi1.min(), cqi1.max())
    assert (0 <= cqi2.min()) and (cqi2.max() <= 15), (cqi2.min(), cqi2.max())
    assert ri_.shape == cqi1.shape == cqi2.shape, (ri_.shape, cqi1.shape, cqi2.shape)
    ones = torch.ones_like(ri_)
    cw1 = _rate(ones, cqi1)
    cw2 = _rate(ones, cqi2)

    total_rate = torch.zeros_like(ri_, device=ri_.device, dtype=torch.float)
    total_rate[ri_==1] =   cw1[ri_==1]
    total_rate[ri_==2] =   cw1[ri_==2] +   cw2[ri_==2]
    total_rate[ri_==3] =   cw1[ri_==3] + 2*cw2[ri_==3]
    total_rate[ri_==4] = 2*cw1[ri_==4] + 2*cw2[ri_==4]
    
    return total_rate


