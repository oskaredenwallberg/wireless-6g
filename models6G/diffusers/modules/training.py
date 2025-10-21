import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .diffusion import CategoricalDiffusionModel
from .metrics import field_accuracies

class EarlyStopper:
    def __init__(self, patience: int):
        self.patience = patience
        self.count = 0
        self.min_loss = float("inf")

    def check(self, loss: float) -> bool:
        if loss < self.min_loss:
            self.min_loss = loss
            self.count = 0
        else:
            self.count += 1

        if self.count >= self.patience:
            return True
        
        return False

    def reset(self) -> None:
        self.count = 0
        self.min_loss = float("inf")


def train_one_epoch(
        model : CategoricalDiffusionModel,
        dataloader : DataLoader,
        optimizer : torch.optim.Optimizer,
        device : str,
    ) -> tuple[float, torch.Tensor]:
    model.train()
    n_batches = 0
    running_loss = 0.0
    running_accs = torch.zeros(5, dtype=torch.float32, device=device)
    
    for csi_src, csi_tgt, *conditions in tqdm(dataloader):
        csi_src: torch.Tensor
        csi_tgt: torch.Tensor
        csi_src = csi_src.to(device).long()
        csi_tgt = csi_tgt.to(device).long()
        conditions: list[torch.Tensor]
        conditions = [c.to(device) for c in conditions]

        logits = model.forward(csi_src, csi_tgt, conditions)
        loss = model.denoiser.ce_loss(logits, csi_tgt)

        running_accs += field_accuracies(logits, csi_tgt)

        optimizer.zero_grad(set_to_none=True)  # clear param.grad
        loss.backward()                        # compute new grad
        optimizer.step()                       # update weights

        running_loss += loss.item()
        n_batches += 1

    mean_loss = running_loss / n_batches
    mean_accs = (running_accs / n_batches).tolist()

    return mean_loss, mean_accs


def evaluate(
        model : CategoricalDiffusionModel,
        dataloader : DataLoader,
        device : str,
    ) -> tuple[float, torch.Tensor]:
    model.eval()
    n_batches = 0
    running_loss = 0.0
    running_accs = torch.zeros(5, dtype=torch.float32, device=device)

    with torch.no_grad():
        for csi_src, csi_tgt, *conditions in dataloader:
            csi_src: torch.Tensor
            csi_tgt: torch.Tensor
            csi_src = csi_src.to(device).long()
            csi_tgt = csi_tgt.to(device).long()
            conditions: list[torch.Tensor]
            conditions = [c.to(device) for c in conditions]

            logits = model.forward(csi_src, csi_tgt, conditions)
            loss = model.denoiser.ce_loss(logits, csi_tgt)

            running_accs += field_accuracies(logits, csi_tgt)

            running_loss += loss.item()
            n_batches += 1

    mean_loss = running_loss / n_batches
    mean_accs = (running_accs / n_batches).tolist()

    return mean_loss, mean_accs

def train(
        model : CategoricalDiffusionModel,
        train_dataloader : DataLoader,
        val_dataloader : DataLoader,
        optimizer : torch.optim.Optimizer,
        device : str,
        epochs : int,
        patience : int = None,
    ) -> dict[str, dict[str, list]]:
    model.to(device)
    history = {
        "train": {
            "loss": [],
            "accs": [],
        },
        "val": {
            "loss": [],
            "accs": [],
        }
    }

    early_stopper = EarlyStopper(patience) if patience is not None else None

    for e in range(epochs):
        train_loss, train_accs = train_one_epoch(model, train_dataloader, optimizer, device)
        val_loss, val_accs = evaluate(model, val_dataloader, device)

        history["train"]["loss"].append(train_loss)
        history["train"]["accs"].append(train_accs)
        history["val"]["loss"].append(val_loss)
        history["val"]["accs"].append(val_accs)

        train_loss = round(train_loss, ndigits=4)
        train_accs = [round(a, ndigits=4) for a in train_accs]
        val_loss = round(val_loss, ndigits=4)
        val_accs = [round(a, ndigits=4) for a in val_accs]

        print(f"Epoch {e+1}  -  T: Loss {train_loss}, Accs: {train_accs}  -  V: Loss {val_loss}, Accs: {val_accs}")

        if early_stopper is not None and early_stopper.check(val_loss):
            print(f"Stopped training at epoch {e+1} due to early stopping.")
            break
    
    return history
