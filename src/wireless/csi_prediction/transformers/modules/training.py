import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import time
from tqdm import tqdm
from datetime import datetime
import math
import os

from .metrics import head_accuracy, head_mae, combine_pmi, csi_predictions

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

def flatten_tokens(t: torch.Tensor) -> torch.Tensor:
    assert t.ndim == 3, t.ndim
    b, n, d = t.shape
    return t.reshape(b*n, d)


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
        logits = [flatten_tokens(l) for l in logits]
        csi_tgt = flatten_tokens(csi_tgt)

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

            # flatten (K = num fields, i.e. 5; C = field cardinality)
            logits = [flatten_tokens(l) for l in logits]  # [K, B, 100, C] -> [K, B*100, C]
            csi_tgt = flatten_tokens(csi_tgt)             #    [B, 100, K] ->    [B*100, K]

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
        dl_trn : DataLoader,
        dl_val : DataLoader,
        dl_tst : DataLoader,
        optimizer : torch.optim.Optimizer,
        scheduler : torch.optim.lr_scheduler.CosineAnnealingWarmRestarts,
        loss_fn : nn.Module,
        device : str,
        epochs : int,
        warmup_epochs : int,
        patience : "int | None",
        path : str,  # path to folder where results are stored
        bs_number : int,
        cv_fold : int,
    ) -> None:
    model.to(device)
    
    assert (epochs - warmup_epochs - 1) % scheduler.T_0 == scheduler.T_0 - 1, (epochs, warmup_epochs, scheduler.T_0)
    early_stopper = EarlyStopper(patience) if patience is not None else None
    writer = ResultWriter(path, bs_number, cv_fold)

    writer.write_header("trn")
    writer.write_header("val")
    writer.write_header("tst")

    for e in range(epochs):
        start = time.time()
        loss_trn, accs_trn, maes_trn = train_one_epoch(model, dl_trn, optimizer, loss_fn, device)
        time_trn = time.time() - start

        start = time.time()
        loss_val, accs_val, maes_val = evaluate(model, dl_val, loss_fn, device)
        time_val = time.time() - start

        if e > warmup_epochs:
            scheduler.step()

        # train logging
        loss_trn = [round(l, ndigits=5) for l in loss_trn]
        accs_trn = [round(a, ndigits=5) for a in accs_trn]
        maes_trn = [round(m, ndigits=5) for m in maes_trn]
        time_trn = round(time_trn, ndigits=2)
        writer.write_row("trn", vals=[e+1, *loss_trn, *accs_trn, *maes_trn, time_trn, datetime.now()])
        mean_loss_trn = round(sum(loss_trn)/len(loss_trn), 5)

        # validation logging
        loss_val = [round(l, ndigits=5) for l in loss_val]
        accs_val = [round(a, ndigits=5) for a in accs_val]
        maes_val = [round(m, ndigits=5) for m in maes_val]
        time_val = round(time_val, ndigits=2)
        writer.write_row("val", vals=[e+1, *loss_val, *accs_val, *maes_val, time_val, datetime.now()])
        mean_loss_val = round(sum(loss_val)/len(loss_val), 5)
        
        if (e+1)%8 == 0:
            print(f"Epoch {e+1}  -  T: Loss {mean_loss_trn}, MAEs: {maes_trn} ({time_trn}s)  -  V: Loss {mean_loss_val}, MAEs: {maes_val} ({time_val}s)")

        if early_stopper is not None and early_stopper.check(loss_val):
            print(f"Stopped training at epoch {e+1} due to early stopping.")
            break
    
    loss_tst, accs_tst, maes_tst = evaluate(model, dl_tst, loss_fn, device)
    loss_tst = [round(l, ndigits=5) for l in loss_tst]
    accs_tst = [round(a, ndigits=5) for a in accs_tst]
    maes_tst = [round(m, ndigits=5) for m in maes_tst]

    writer.write_row("tst", vals=[e+1, *loss_tst, *accs_tst, *maes_tst, "N/A", datetime.now()])
    

    

class ResultWriter:
    def __init__(self, path:str, bs_number: int, cv_fold: int):
        self.path = path
        self.bs_number = bs_number
        self.cv_fold = cv_fold
        fields = ["ri", "cqi1", "cqi2", "i11", "i13", "pmi"]
        self.header_cols = ["e", *["loss_"+f for f in fields[:-1]], *["acc_"+f for f in fields], *["mae_"+f for f in fields], "time", "when"]
    
    def write_header(self, split: str):
        self.write_row(split, self.header_cols)

    def write_row(self, split: str, vals: list):
        assert isinstance(split, str), split
        assert len(vals) == len(self.header_cols), (len(vals), len(self.header_cols))
        with open(self.path+f"BS{self.bs_number}/{split}{self.cv_fold}.csv", "a", encoding="utf-8") as f:
            f.write(",".join(str(v) for v in vals) + "\n")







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