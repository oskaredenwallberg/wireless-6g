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


def head_confidence(logits: torch.Tensor):
    confidence = torch.stack([l.softmax(dim=1).max(dim=1).values.mean().detach() for l in logits]).float()
    return confidence.to(logits[0].device)


def head_l1_brier(logits: torch.Tensor, labels: torch.Tensor):  # Linear Brier Score
    # uniform = 2 * (cardinalities - 1) / cardinalities.square()
    cardinalities = torch.tensor([4,16,16,24,5], device=labels.device)  # *CSI + PMI
    l1_brier = torch.zeros(5, device=labels.device)
    for i in range(5):
        onehots = torch.nn.functional.one_hot(labels[:,i], cardinalities[i])
        softmax = logits[i].softmax(dim=1)
        l1_brier[i] = (onehots - softmax).abs().mean()# / uniform[i]  # Normalize?
        
    return l1_brier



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

    confidences = head_confidence(logits)
    print(confidences)
    

    # l1_brier = head_l1_brier(logits, labels)
    # print(l1_brier)

    # predictions = csi_predictions(logits)
    # predictions = torch.cat([predictions, combine_pmi(predictions)[:,-1].unsqueeze(1)], dim=1)
    # labels = torch.cat([labels, combine_pmi(labels)[:,-1].unsqueeze(1)], dim=1)
    # assert predictions.shape == labels.shape == (batch_size, 6), predictions.shape

    # accs = head_accuracy(predictions, labels)
    # print(accs)

    # maes = head_mae(predictions, labels)
    # print(maes)





    # Epoch 1
    0.6938,0.3603,0.6156,0.2636,0.7183,0.2223   # accuracy
    0.6807,0.3136,0.5542,0.1745,0.6974          # confidence
    0.1562,0.2315,0.2306,0.2501,0.1984,0.1659   # MAE

    # Epoch 135
    0.9780,0.7940,0.8865,0.7358,0.9380,0.7128   # accuracy
    0.9781,0.8015,0.8856,0.7700,0.9426          # confidence
    0.0074,0.019,0.0161,0.0899,0.0267,0.0485    # MAE

    # They’re close because your model is well calibrated 
    # — meaning its predicted probabilities (confidence) 
    #   correspond closely to actual correctness (accuracy).

    # If your model predicts a class with 0.80 average softmax 
    # confidence, and that class is correct about 80 % of the 
    # time, it’s calibrated.




if __name__=="__main__":
    main()