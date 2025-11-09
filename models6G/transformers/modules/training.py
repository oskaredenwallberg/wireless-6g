import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import time
from tqdm import tqdm
from datetime import datetime
import math

from .metrics import head_accuracy, head_mae, head_confidence, combine_pmi, csi_predictions
from .data import azi_to_i11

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

def flatten_n_tokens(t: torch.Tensor) -> torch.Tensor:
    assert t.ndim == 3, t.ndim
    b, n, d = t.shape
    return t.reshape(b*n, d)

def ce_loss(
        logits: list[torch.Tensor], 
        labels: torch.Tensor, 
        label_smoothing: float
    ) -> torch.Tensor:
    assert labels.dtype == torch.long, labels.dtype
    assert labels.ndim == 2, labels.ndim
    assert labels.size(1) == len(logits), (labels.shape, len(logits))

    losses = []
    for k in range(labels.size(1)):
        logits_k = logits[k]
        labels_k = labels[:,k]
        loss_k = nn.functional.cross_entropy(logits_k, labels_k, label_smoothing=label_smoothing) # / math.log(logits_k.size(-1))
        losses.append(loss_k / len(logits_k[0]))
    
    return losses


class ProximityCrossEntropyLoss(nn.Module):
    def __init__(
            self,
            k : list[int],
            tau : list[float],
            wrap : list[bool],
            device : torch.device,
            ):
        super().__init__()
        assert len(k) == len(tau) == len(wrap), (len(k), len(tau), len(wrap))
        self.n_fields = len(k)
        self.k = k
        self.tau = tau
        self.wrap = wrap
        self.proximity_matricies = [
            self.proximity_matrix(k[j], tau[j], wrap[j], device) 
            for j in range(self.n_fields)
        ]

    def proximity_matrix(self, k: int, tau: float, wrap: bool, device: torch.device):
        f_prox = lambda i, j: min(abs(i-j), k - abs(i-j)) if wrap else abs(i-j)
        prox_matrix = torch.tensor(
            [[-f_prox(i,j) / (tau + 1e-8) for j in range(k)] for i in range(k)],
            device=device
        ).exp().float()
        return prox_matrix / prox_matrix.sum(dim=1, keepdim=True)
    
    def forward(
            self, 
            logits: 
            list[torch.Tensor], 
            labels: torch.Tensor,
        ) -> torch.Tensor:
        assert len(logits) == labels.size(-1) == self.n_fields, (len(labels), logits.shape)

        losses = []
        for j in range(self.n_fields):
            proximities_j = self.proximity_matricies[j]
            proba_j = proximities_j[labels[:, j]]
            loss_j = F.cross_entropy(logits[j], proba_j) / math.log(self.k[j])
            losses.append(loss_j)
        
        return losses
        



def azi_loss(azi_prd: torch.Tensor, azi_tgt: torch.Tensor) -> torch.Tensor:
    assert azi_prd.ndim == azi_tgt.ndim == 2, (azi_prd.ndim, azi_tgt.ndim)
    assert azi_prd.size(1) == azi_tgt.size(1) == 2, (azi_prd.shape, azi_tgt.shape)
    assert azi_prd.dtype == azi_tgt.dtype == torch.float32, (azi_prd.dtype, azi_tgt.dtype)

    azi_prd = azi_prd.div(azi_prd.norm(dim=-1, keepdim=True) + 1e-8)
    azi_tgt = azi_tgt.div(azi_tgt.norm(dim=-1, keepdim=True) + 1e-8)

    delta_cos = (azi_prd * azi_tgt).sum(dim=1)
    return 0.5 * (1.0 - delta_cos.mean())


def train_one_epoch(
        model : nn.Module,
        dataloader : DataLoader,
        optimizer : torch.optim.Optimizer,
        loss_fn : nn.Module,
        device : str,
    ) -> tuple[list]:
    model.train()
    n_batches = 0
    running_loss = torch.zeros(5, dtype=torch.float32, device=device)
    running_accs = torch.zeros(6, dtype=torch.float32, device=device)
    running_maes = torch.zeros(6, dtype=torch.float32, device=device)
    
    for csi_src, csi_tgt, conditions in tqdm(dataloader):
        csi_src: torch.Tensor
        csi_tgt: torch.Tensor
        conditions: torch.Tensor
        csi_src = csi_src.to(device).long()
        csi_tgt = csi_tgt.to(device).long()
        conditions = conditions.to(device).float()
        logits = model(csi_src, conditions)

        # flatten
        logits = [flatten_n_tokens(l) for l in logits]
        csi_tgt = flatten_n_tokens(csi_tgt)

        # proximity based cross entropy loss
        losses: list[torch.Tensor] = loss_fn(logits, csi_tgt)
        loss = sum(losses) / len(losses)

        csi_prd = csi_predictions(logits)
        csi_prd = torch.cat([csi_prd, combine_pmi(csi_prd)], dim=1)
        csi_tgt = torch.cat([csi_tgt, combine_pmi(csi_tgt)], dim=1)
        assert csi_prd.size(1) == 6, csi_prd.shape
        assert csi_tgt.size(1) == 6, csi_tgt.shape

        running_loss += torch.tensor([l.item() for l in losses], device=device)
        running_accs += head_accuracy(csi_prd, csi_tgt)
        running_maes += head_mae(csi_prd, csi_tgt)

        optimizer.zero_grad(set_to_none=True)  # clear param.grad
        loss.backward()                        # compute new grad
        optimizer.step()                       # update weights

        n_batches += 1

    mean_loss = (running_loss / n_batches).tolist()
    mean_accs = (running_accs / n_batches).tolist()
    mean_maes = (running_maes / n_batches).tolist()

    return mean_loss, mean_accs, mean_maes


def evaluate(
        model : nn.Module,
        dataloader : DataLoader,
        loss_fn : nn.Module,
        device : str,
    ) -> tuple[list]:
    model.eval()
    n_batches = 0
    running_loss = torch.zeros(5, dtype=torch.float32, device=device)
    running_accs = torch.zeros(6, dtype=torch.float32, device=device)
    running_maes = torch.zeros(6, dtype=torch.float32, device=device)

    with torch.no_grad():
        for csi_src, csi_tgt, conditions in dataloader:
            csi_src: torch.Tensor
            csi_tgt: torch.Tensor
            conditions: torch.Tensor
            csi_src = csi_src.to(device).long()
            csi_tgt = csi_tgt.to(device).long()
            conditions = conditions.to(device).float()
            logits = model(csi_src, conditions)

            # flatten
            logits = [flatten_n_tokens(l) for l in logits]
            csi_tgt = flatten_n_tokens(csi_tgt)

            # proximity based cross entropy loss
            losses: list[torch.Tensor] = loss_fn(logits, csi_tgt)
            loss = sum(losses) / len(losses)

            csi_prd = csi_predictions(logits)
            csi_prd = torch.cat([csi_prd, combine_pmi(csi_prd)], dim=1)
            csi_tgt = torch.cat([csi_tgt, combine_pmi(csi_tgt)], dim=1)
            assert csi_prd.size(1) == 6, csi_prd.shape
            assert csi_tgt.size(1) == 6, csi_tgt.shape

            running_loss += torch.tensor([l.item() for l in losses], device=device)
            running_accs += head_accuracy(csi_prd, csi_tgt)
            running_maes += head_mae(csi_prd, csi_tgt)

            n_batches += 1

    mean_loss = (running_loss / n_batches).tolist()
    mean_accs = (running_accs / n_batches).tolist()
    mean_maes = (running_maes / n_batches).tolist()

    return mean_loss, mean_accs, mean_maes


def train(
        model : nn.Module,
        dataloader_trn : DataLoader,
        dataloader_val : DataLoader,
        optimizer : torch.optim.Optimizer,
        scheduler : torch.optim.lr_scheduler.CosineAnnealingWarmRestarts,
        loss_fn : nn.Module,
        device : str,
        epochs : int,
        warmup_epochs : int,
        bs_number : int,
        path : str,  # path to folder where results are stored
        patience : int = None,
    ) -> None:
    model.to(device)
    fields = ["ri", "cqi1", "cqi2", "i11", "i13", "pmi"]
    cols = [*["loss_"+f for f in fields], *["acc_"+f for f in fields], *["mae_"+f for f in fields], "time", "when"]

    assert (epochs - warmup_epochs - 1) % scheduler.T_0 == scheduler.T_0 - 1, (epochs, warmup_epochs, scheduler.T_0)
    
    # with open(path+f"trn/bs{bs_number}.csv", "a", encoding="utf-8") as f:
    #     f.write(",".join(cols) + "\n")

    # with open(path+f"val/bs{bs_number}.csv", "a", encoding="utf-8") as f:
    #     f.write(",".join(cols) + "\n")

    early_stopper = EarlyStopper(patience) if patience is not None else None

    for e in range(epochs):
        start = time.time()
        loss_trn, accs_trn, maes_trn = train_one_epoch(model, dataloader_trn, optimizer, loss_fn, device)
        time_trn = time.time() - start

        start = time.time()
        loss_val, accs_val, maes_val = evaluate(model, dataloader_val, loss_fn, device)
        time_val = time.time() - start

        if e > warmup_epochs:
            scheduler.step()

        loss_trn = [round(l, ndigits=4) for l in loss_trn]
        accs_trn = [round(a, ndigits=4) for a in accs_trn]
        maes_trn = [round(m, ndigits=4) for m in maes_trn]
        time_trn = round(time_trn, ndigits=2)
        loss_val = [round(l, ndigits=4) for l in loss_val]
        accs_val = [round(a, ndigits=4) for a in accs_val]
        maes_val = [round(m, ndigits=4) for m in maes_val]
        time_val = round(time_val, ndigits=2)
        
        # with open(path+f"trn/bs{bs_number}.csv", "a", encoding="utf-8") as f:
        #     f.write(",".join(str(v) for v in [loss_trn, *accs_trn, *maes_trn, *conf_trn, time_trn, datetime.now()]) + "\n")

        # with open(path+f"val/bs{bs_number}.csv", "a", encoding="utf-8") as f:
        #     f.write(",".join(str(v) for v in [loss_val, *accs_val, *maes_val, *conf_val, time_val, datetime.now()]) + "\n")
        
        mean_loss_trn = round(sum(loss_trn)/len(loss_trn), 4)
        mean_loss_val = round(sum(loss_val)/len(loss_val), 4)
        print(f"Epoch {e+1}  -  T: Loss {mean_loss_trn}, MAEs: {maes_trn} ({time_trn}s)  -  V: Loss {mean_loss_val}, MAEs: {maes_val} ({time_val}s)")
        print(f"                T: Losses: {loss_trn}  -  V: Losses: {loss_val}")

        if early_stopper is not None and early_stopper.check(loss_val):
            print(f"Stopped training at epoch {e+1} due to early stopping.")
            break
    









# def compute_loss(
#         logits : torch.Tensor, 
#         y_onehot : torch.Tensor, 
#         head_dims : torch.Tensor
# ) -> tuple[torch.FloatType, torch.Tensor]:
#     assert logits.ndim == 2 and y_onehot.ndim == 2, "Expcted shape [B, 65]"
#     assert logits.shape == y_onehot.shape, "Must have same shape"
#     ce = nn.CrossEntropyLoss(reduction="mean")

#     head_weights = head_dims / head_dims.sum()  # NOTE, Is this worth having, underprio RI and PMIi13?

#     n_heads = head_dims.shape[0]
#     losses = torch.zeros(n_heads)
#     accuracies = torch.zeros(n_heads)

#     for i, h_dim in enumerate(head_dims):  # [4, 16, 16, 24, 5]
#         offset = torch.sum(head_dims[:i])  # [0, 4, 20, 36, 60]
#         logits_h = logits[:, offset:offset+h_dim]
#         target_h = y_onehot[:, offset:offset+h_dim]
#         target_i = target_h.argmax(dim=1)
        
#         loss_h: torch.Tensor = ce(logits_h, target_i)  # mean across batch
#         losses[i] = loss_h

#         pred_h = logits_h.argmax(dim=1)
#         accuracy_h = pred_h.eq(target_h.argmax(dim=1)).float().mean()
#         accuracies[i] = accuracy_h.item()
    
#     loss = losses.mul(head_weights).sum()  # weighted sum of losses
#     return loss, accuracies