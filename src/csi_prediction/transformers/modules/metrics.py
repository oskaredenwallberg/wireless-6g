import torch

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
