import torch



def field_accuracies(logits: list[torch.Tensor], labels: torch.Tensor):
    batch_size = labels.size(0)

    assert labels.ndim == 2, labels.ndim
    assert labels.size(1) == 5, labels.shape
    assert labels.dtype == torch.long, labels.dtype

    predictions = torch.stack([torch.argmax(l, dim=1) for l in logits], dim=1)
    
    assert predictions.shape == labels.shape, predictions.shape
    assert predictions.dtype == torch.long, predictions.dtype

    accuracies = predictions.eq(labels).sum(dim=0) / batch_size

    assert accuracies.ndim == 1, accuracies.ndim
    assert accuracies.size(0) == 5, accuracies.shape
    assert accuracies.dtype == torch.float32, accuracies.dtype

    return accuracies

