import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

def to_dataloader(
        x : torch.Tensor,
        y : torch.Tensor,
        batch_size : int,
        shuffle : bool
) -> DataLoader:
    x = x.unsqueeze(-1)  # add input dimension
    dataset = TensorDataset(x, y)
    dataloader = DataLoader(dataset=dataset, batch_size=batch_size, shuffle=shuffle)
    return dataloader


def compute_loss(
        logits : torch.Tensor, 
        y_onehot : torch.Tensor, 
        head_dims : torch.Tensor
) -> tuple[torch.FloatType, torch.Tensor]:
    assert logits.ndim == 2 and y_onehot.ndim == 2, "Expcted shape [B, 65]"
    assert logits.shape == y_onehot.shape, "Must have same shape"
    ce = nn.CrossEntropyLoss(reduction="mean")

    head_weights = head_dims / head_dims.sum()  # NOTE, Is this worth having, underprio RI and PMIi13?

    n_heads = head_dims.shape[0]
    losses = torch.zeros(n_heads)
    accuracies = torch.zeros(n_heads)

    for i, h_dim in enumerate(head_dims):  # [4, 16, 16, 24, 5]
        offset = torch.sum(head_dims[:i])  # [0, 4, 20, 36, 60]
        logits_h = logits[:, offset:offset+h_dim]
        target_h = y_onehot[:, offset:offset+h_dim]
        target_i = target_h.argmax(dim=1)
        
        loss_h: torch.Tensor = ce(logits_h, target_i)  # mean across batch
        losses[i] = loss_h

        pred_h = logits_h.argmax(dim=1)
        accuracy_h = pred_h.eq(target_h.argmax(dim=1)).float().mean()
        accuracies[i] = accuracy_h.item()
    
    loss = losses.mul(head_weights).sum()  # weighted sum of losses
    return loss, accuracies



def train_one_epoch(
        model : nn.Module,
        dataloader : DataLoader,
        optmizer : torch.optim.Optimizer,
        head_dims : list[int],
        device : torch.device,
) -> tuple[float]:
    model.train().to(device)

    loss_total = 0.0
    n_batches = 0

    for x_batch, y_batch in dataloader:
        x_batch: torch.Tensor
        y_batch: torch.Tensor
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)

        optmizer.zero_grad(set_to_none=True)

        logits = model(x_batch)
        loss, _ = compute_loss(logits, y_batch, head_dims)
        loss: torch.Tensor
        
        loss.backward()
        optmizer.step()

        loss_total += loss.item()
        n_batches += 1

    return loss_total / n_batches


def evaluate(
        model: nn.Module,
        dataloader : DataLoader,
        head_dims : torch.Tensor,
        device : torch.device,
) -> tuple[torch.FloatType, torch.Tensor]:
    model.eval().to(device)

    n_heads = head_dims.shape[0]
    loss_total = 0.0
    n_batches = 0
    accuracies = torch.zeros(n_heads)

    for x_batch, y_batch in dataloader:
        x_batch: torch.Tensor
        y_batch: torch.Tensor
        x_batch, y_batch = x_batch.to(device), y_batch.to(device)

        logits = model(x_batch)
        loss, accuracy_batch = compute_loss(logits, y_batch, head_dims)
        loss: torch.Tensor

        # batch_size = x_batch.shape[0]
        loss_total += loss.item()
        n_batches += 1
        accuracies += accuracy_batch
        
    return loss_total/n_batches, accuracies/n_batches


def train(
        model : nn.Module,
        epochs : int,
        dataloader_train : DataLoader,
        dataloader_val : DataLoader,
        optimizer : torch.optim.Optimizer,
        head_dims : torch.Tensor,
        device : torch.device,
) -> dict:
    history = dict()
    history["loss_train"] = []
    history["loss_val"] = []
    history["accuracies"] = []

    for e in range(epochs):
        loss_train = train_one_epoch(model, dataloader_train, optimizer, head_dims, device)
        loss_val, accuracies = evaluate(model, dataloader_val, head_dims, device)

        history["loss_train"].append(loss_train)
        history["loss_val"].append(loss_val)
        history["accuracies"].append(accuracies)

        print(f"Epoch {e+1}  -  Train Loss {loss_train} : Val Loss {loss_val} : Eval Acc {accuracies}")
    
    print("Training Complete.")


