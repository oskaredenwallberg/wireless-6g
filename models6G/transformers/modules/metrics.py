import torch

#########################  POWER ALLOCATION  ##########################

RATE_LOOKUP = torch.tensor([
    0, 20.064, 30.888, 49.632, 79.464, 115.632, 
    155.232, 194.832, 252.912, 317.856, 360.360, 
    438.768, 514.800, 597.168, 675.576, 733.392,
], dtype=torch.float32).mul(10 * 100)

def _rate(ri: torch.Tensor, cqi: torch.Tensor) -> torch.Tensor:
    assert ((1 <= ri).all() & (ri <= 4).all()), (ri.min(), ri.max())
    assert ((0 <= cqi).all() & (cqi <= 15).all()), (cqi.min(), cqi.max())
    assert ri.shape == cqi.shape, (ri.shape, cqi.shape)
    RATE_LOOKUP.to(ri.device)
    return ri * RATE_LOOKUP[cqi]

def rate_total(ri: torch.Tensor, cqi1: torch.Tensor, cqi2: torch.Tensor) -> torch.Tensor:
    ri_ = ri+1  # shift to 1..4 from 0..3
    assert ((1 <= ri_).all() & (ri_ <= 4).all()), (ri_.min(), ri_.max())
    assert ((0 <= cqi1).all() & (cqi1 <= 15).all()), (cqi1.min(), cqi1.max())
    assert ((0 <= cqi2).all() & (cqi2 <= 15).all()), (cqi2.min(), cqi2.max())
    assert ri_.shape == cqi1.shape == cqi2.shape, (ri_.shape, cqi1.shape, cqi2.shape)
    ones = torch.ones_like(ri_)
    cw1 = _rate(ones, cqi1)
    cw2 = _rate(ones, cqi2)

    total_rate = torch.zeros_like(ri_, device=ri_.device, dtype=torch.float)
    total_rate[ri_==1] = cw1[ri_==1]
    total_rate[ri_==2] = cw1[ri_==2] + cw2[ri_==2]
    total_rate[ri_==3] = cw1[ri_==3] + 2*cw2[ri_==3]
    total_rate[ri_==4] = 2*cw1[ri_==4] + 2*cw2[ri_==4]
    
    return total_rate



######################### CSI TRANSFORMATION ##########################

def combine_pmi(csi: torch.Tensor) -> torch.Tensor:
    device = csi.device
    assert csi.ndim == 2, csi.ndim
    assert csi.size(1) == 5, csi.shape
    assert csi.dtype == torch.long, csi.dtype
    ri, _, _, i11, i13 = csi.split(1, dim=1)
    ri = ri+1  # from index to normal values

    ri_values = torch.tensor([1,2,3,4], device=device)
    assert torch.isin(ri, ri_values).all(), (ri.min(), ri.max())
    
    pmi = torch.zeros((ri.size(0), 1), dtype=torch.long, device=device)
    pmi[ri==1] = i11[ri==1].clip(min=0, max=23)

    pmi[(ri==2) & (i13< 3)] = i11[(ri==2) & (i13< 3)].clip(min=0, max=23)
    pmi[(ri==2) & (i13==3)] = i11[(ri==2) & (i13==3)].clip(min=0, max=23) + 24
    pmi[(ri==2) & (i13> 3)] = i11[(ri==2) & (i13> 3)].clip(min=0, max=23) + 48

    pmi[ri==3] = i11[ri==3].clip(min=0, max=23)
    pmi[ri==4] = i11[ri==4].clip(min=0, max=11)

    return pmi.long()

def csi_predictions(logits: list[torch.Tensor]) -> torch.Tensor:
    return torch.stack([torch.argmax(l, dim=1) for l in logits], dim=1).long()

def head_accuracy(predictions: torch.Tensor, labels: torch.Tensor):
    accuracies = predictions.eq(labels).float().mean(dim=0)
    assert accuracies.ndim == 1, accuracies.ndim
    assert accuracies.shape == (6,), accuracies.shape
    assert accuracies.dtype == torch.float32, accuracies.dtype
    return accuracies

def head_mae(predictions: torch.Tensor, labels: torch.Tensor):
    cardinalities = torch.tensor([4,16,16,12,5,74], device=labels.device).float()
    maes = torch.zeros((6,), device=labels.device).float()
    i11_k = 3
    for k in range(labels.size(1)):
        preds_k = predictions[:,k]
        labels_k = labels[:,k]
        if k == i11_k:
            diff = (preds_k - labels_k).abs()
            maes[k] = torch.min(diff, 24-diff).float().mean(dim=0) / (cardinalities[k] - 1)
        else:
            maes[k] = (preds_k - labels_k).abs().float().mean(dim=0) / (cardinalities[k] - 1)
        
    assert maes.ndim == 1, maes.ndim
    assert maes.shape == (6,), maes.shape
    assert maes.dtype == torch.float32, maes.dtype

    return maes

# def head_confidence(logits: torch.Tensor):
#     confidence = torch.stack([l.softmax(dim=1).max(dim=1).values.mean().detach() for l in logits]).float()
#     return confidence.to(logits[0].device)


# def head_l1_brier(logits: torch.Tensor, labels: torch.Tensor):  # Linear Brier Score
#     # uniform = 2 * (cardinalities - 1) / cardinalities.square()
#     cardinalities = torch.tensor([4,16,16,24,5], device=labels.device)  # *CSI + PMI
#     l1_brier = torch.zeros(5, device=labels.device)
#     for i in range(5):
#         onehots = torch.nn.functional.one_hot(labels[:,i], cardinalities[i])
#         softmax = logits[i].softmax(dim=1)
#         l1_brier[i] = (onehots - softmax).abs().mean()# / uniform[i]  # Normalize?
        
#     return l1_brier




def main():
    
    # n = 20
    # ri = torch.randint(0, 4, (n,))
    # cqi = torch.randint(0, 16, (n,))
    # print(_rate(ri, cqi))

    # n = 20
    # ri = torch.randint(0, 4, (n,))
    # cqi1 = torch.randint(0, 16, (n,))
    # cqi2 = torch.randint(0, 16, (n,))
    # print(rate_total(ri, cqi1, cqi2))
    pass

if __name__=="__main__":
    main()