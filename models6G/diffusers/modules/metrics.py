import torch

def combine_pmi(csi: torch.Tensor) -> torch.Tensor:
    device = csi.device
    assert csi.ndim == 2, csi.ndim
    assert csi.size(1) == 5, csi.shape
    assert csi.dtype == torch.long, csi.dtype
    ri, _, _, i11, i13 = csi.split([1,1,1,1,1], dim=1)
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

    return torch.cat([csi[:,:3], pmi], dim=1).long()


def csi_predictions(logits: list[torch.Tensor]) -> torch.Tensor:
    return torch.stack([torch.argmax(l, dim=1) for l in logits], dim=1).long()



def head_accuracy(predictions: torch.Tensor, labels: torch.Tensor):
    accuracies = predictions.eq(labels).float().mean(dim=0)
    assert accuracies.ndim == 1, accuracies.ndim
    assert accuracies.shape == (6,), accuracies.shape
    assert accuracies.dtype == torch.float32, accuracies.dtype
    return accuracies



def head_mae(predictions: torch.Tensor, labels: torch.Tensor):
    cardinalities = torch.tensor([4,16,16,24,5,72], device=labels.device) # *CSI + PMI
    maes = predictions.sub(labels).abs().float().mean(dim=0)
    maes = maes / (cardinalities-1)
    assert maes.ndim == 1, maes.ndim
    assert maes.shape == (6,), maes.shape
    assert maes.dtype == torch.float32, maes.dtype

    return maes


def head_l1_brier(logits: torch.Tensor, labels: torch.Tensor):  # Linear Brier Score
    # uniform = 2 * (cardinalities - 1) / cardinalities.square()
    cardinalities = torch.tensor([4,16,16,24,5], device=labels.device)  # *CSI + PMI
    l1_brier = torch.zeros(5, device=labels.device)
    for i in range(5):
        onehots = torch.nn.functional.one_hot(labels[:,i], cardinalities[i])
        softmax = logits[i].softmax(dim=1)
        l1_brier[i] = (onehots - softmax).abs().mean()# / uniform[i]  # Normalize?
        
    return l1_brier


def head_confidences(logits: torch.Tensor, labels: torch.Tensor):
    return torch.tensor([l.softmax(dim=1).max(dim=1).values.mean() for l in logits], device=labels.device)


    




def main():
    # logits (10 × num_classes) and integer labels for each head
    logits = torch.tensor([
        [3.2, 1.1, 0.8, 0.2, 1.2, 0.5, 2.7, 1.1, 0.9, 0.2, 0.3, 0.1, 0.5, 0.8, 0.7, 1.0, 0.3, 0.2, 0.1, 0.0, 1.3, 0.2, 2.6, 1.3, 1.0, 0.4, 0.6, 0.6, 0.4, 0.5, 0.6, 1.0, 0.2, 0.5, 0.3, 0.3, 1.1, 0.9, 2.4, 0.7, 0.3, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.1, 1.5, 0.9, 0.4, 0.3],
        [0.5, 2.3, 1.9, 0.1, 0.4, 0.3, 0.5, 2.6, 1.9, 0.2, 0.3, 0.4, 0.9, 1.1, 0.5, 0.2, 0.1, 0.1, 0.2, 0.0, 0.1, 0.5, 0.4, 2.8, 2.2, 0.1, 0.2, 0.2, 1.2, 0.5, 0.5, 0.6, 0.1, 0.3, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 1.8, 2.2, 1.0, 0.4, 0.2, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 1.9, 2.4, 0.7, 0.4],
        [0.4, 0.6, 2.2, 1.9, 2.4, 1.1, 0.9, 0.8, 0.6, 0.4, 0.3, 0.1, 0.2, 0.1, 0.5, 0.4, 0.2, 0.1, 0.1, 0.1, 2.8, 1.6, 0.9, 0.7, 0.5, 0.5, 0.5, 0.2, 0.3, 0.0, 0.8, 0.4, 0.0, 0.1, 0.2, 0.0, 0.9, 1.2, 0.5, 0.2, 0.1, 0.3, 0.6, 1.4, 2.1, 0.8, 0.5, 0.2, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.8, 0.9, 1.5, 2.1, 0.7],
        [1.5, 2.8, 0.2, 0.1, 0.3, 0.4, 0.6, 0.9, 1.1, 2.4, 1.2, 0.9, 0.5, 0.3, 0.2, 0.1, 0.0, 0.0, 0.0, 0.0, 0.3, 0.6, 0.4, 1.3, 1.4, 2.6, 1.1, 0.6, 0.8, 0.1, 0.3, 0.3, 0.1, 0.1, 0.2, 0.2, 2.2, 1.3, 0.8, 0.4, 0.2, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.4, 0.3, 0.5, 2.1, 1.9],
        [2.1, 1.7, 0.5, 0.2, 1.1, 0.9, 0.7, 0.4, 0.2, 1.5, 2.2, 1.3, 0.8, 0.4, 0.3, 0.2, 0.1, 0.0, 0.0, 0.0, 1.0, 1.0, 1.1, 0.1, 0.1, 1.1, 2.2, 1.0, 0.9, 0.6, 0.5, 0.8, 0.1, 0.5, 0.1, 0.1, 0.3, 0.5, 1.4, 2.1, 0.9, 0.3, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.2, 1.3, 0.8, 0.4, 0.2],
        [0.2, 0.4, 0.8, 2.1, 0.2, 0.3, 0.4, 0.5, 1.6, 2.1, 0.9, 0.7, 0.5, 0.4, 0.2, 0.2, 0.1, 0.0, 0.0, 0.0, 0.4, 0.3, 0.4, 0.9, 1.5, 1.9, 0.4, 0.7, 0.9, 0.6, 0.2, 0.2, 0.1, 0.2, 0.0, 0.4, 0.1, 0.3, 0.6, 1.2, 1.9, 2.3, 0.8, 0.5, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.3, 0.5, 1.4, 2.1, 0.9],
        [1.3, 2.9, 0.7, 0.3, 0.1, 0.2, 0.3, 0.4, 0.7, 0.8, 0.9, 2.4, 1.9, 1.5, 0.6, 0.4, 0.3, 0.2, 0.1, 0.0, 0.0, 0.2, 0.1, 0.1, 0.5, 1.2, 0.6, 2.1, 2.3, 1.3, 0.0, 0.7, 0.3, 0.2, 0.2, 0.3, 0.3, 0.6, 1.4, 2.1, 0.9, 0.3, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.3, 0.6, 1.2, 1.9],
        [2.2, 2.1, 1.5, 0.5, 2.4, 1.9, 1.3, 0.7, 0.3, 0.1, 0.0, 0.1, 0.3, 0.5, 0.6, 0.8, 1.0, 0.5, 0.3, 0.1, 2.6, 2.3, 0.9, 0.7, 0.7, 0.5, 0.4, 0.1, 0.8, 0.6, 0.9, 0.7, 1.1, 0.6, 0.2, 0.1, 2.2, 1.8, 1.4, 0.9, 0.3, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.2, 1.8, 1.4, 0.9, 0.3],
        [0.8, 0.9, 1.7, 2.5, 1.9, 1.3, 0.8, 0.6, 0.5, 0.2, 0.1, 0.0, 0.3, 1.0, 2.2, 1.5, 1.0, 0.6, 0.4, 0.2, 2.0, 1.1, 0.6, 0.2, 0.3, 0.5, 0.5, 0.2, 0.1, 0.9, 2.4, 1.4, 0.8, 0.8, 0.3, 0.3, 1.9, 1.3, 0.8, 0.6, 0.5, 0.2, 0.1, 0.0, 0.3, 1.0, 2.2, 1.5, 1.0, 0.6, 0.4, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.9, 0.8, 0.7, 0.6, 0.3],
        [2.3, 0.9, 0.7, 0.1, 0.3, 0.4, 0.6, 0.9, 1.1, 2.3, 1.2, 0.9, 0.5, 0.3, 0.2, 0.1, 0.0, 0.0, 0.0, 0.0, 0.4, 0.3, 1.0, 1.1, 1.4, 2.2, 1.4, 0.6, 0.1, 0.8, 0.0, 0.7, 0.4, 0.6, 0.1, 0.3, 0.3, 0.4, 0.6, 0.9, 1.1, 2.3, 1.2, 0.9, 0.5, 0.3, 0.2, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.6, 1.2, 1.9, 2.3]
    ]).split([4,16,16,24,5], dim=1)

    labels = torch.tensor([
        [ 1,  0,  3,  2,  0],
        [ 0,  3,  2,  5,  2],
        [ 2,  8,  0, 19,  3],
        [ 2,  5,  4,  0,  4],
        [ 3,  7,  6,  4,  4],
        [ 2,  5,  5,  5,  3],
        [ 2, 14,  8, 21,  4],
        [ 1,  0,  0,  1,  0],
        [ 0, 11,  9, 14,  2],
        [ 3,  5,  4,  5,  3]
    ])

    batch_size = labels.size(0)
    assert labels.shape == (batch_size, 5), labels.shape
    assert labels.dtype == torch.long, labels.dtype

    confidences = head_confidences(logits, labels)
    print(confidences)

    # l1_brier = head_l1_brier(logits, labels)
    # print(l1_brier)

    predictions = csi_predictions(logits)
    predictions = torch.cat([predictions, combine_pmi(predictions)[:,-1].unsqueeze(1)], dim=1)
    labels = torch.cat([labels, combine_pmi(labels)[:,-1].unsqueeze(1)], dim=1)
    assert predictions.shape == labels.shape == (batch_size, 6), predictions.shape

    accs = head_accuracy(predictions, labels)
    print(accs)

    maes = head_mae(predictions, labels)
    print(maes)



if __name__=="__main__":
    main()