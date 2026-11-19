import torch
from torch.utils.data import DataLoader
import time
from tqdm import tqdm
from datetime import datetime

from .diffusion import CategoricalDiffusionModel
from .metrics import head_accuracy, head_mae, head_confidence, combine_pmi, csi_predictions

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
    running_accs = torch.zeros(6, dtype=torch.float32, device=device)
    running_maes = torch.zeros(6, dtype=torch.float32, device=device)
    running_conf = torch.zeros(5, dtype=torch.float32, device=device)
    
    for csi_src, csi_tgt, *conditions in tqdm(dataloader):
        csi_src: torch.Tensor
        csi_tgt: torch.Tensor
        csi_src = csi_src.to(device).long()
        csi_tgt = csi_tgt.to(device).long()
        conditions: list[torch.Tensor]
        conditions = [c.to(device) for c in conditions]

        logits = model.forward(csi_src, csi_tgt, conditions)
        loss = model.denoiser.ce_loss(logits, csi_tgt)

        csi_prd = csi_predictions(logits)
        csi_prd = torch.cat([csi_prd, combine_pmi(csi_prd)[:,-1].unsqueeze(1)], dim=1)
        csi_tgt = torch.cat([csi_tgt, combine_pmi(csi_tgt)[:,-1].unsqueeze(1)], dim=1)

        running_accs += head_accuracy(csi_prd, csi_tgt)
        running_maes += head_mae(csi_prd, csi_tgt)
        running_conf += head_confidence(logits)

        optimizer.zero_grad(set_to_none=True)  # clear param.grad
        loss.backward()                        # compute new grad
        optimizer.step()                       # update weights

        running_loss += loss.item()
        n_batches += 1

    mean_loss = running_loss / n_batches
    mean_accs = (running_accs / n_batches).tolist()
    mean_maes = (running_maes / n_batches).tolist()
    mean_conf = (running_conf / n_batches).tolist()

    return mean_loss, mean_accs, mean_maes, mean_conf


def evaluate(
        model : CategoricalDiffusionModel,
        dataloader : DataLoader,
        device : str,
    ) -> tuple[float, torch.Tensor]:
    model.eval()
    n_batches = 0
    running_loss = 0.0
    running_accs = torch.zeros(6, dtype=torch.float32, device=device)
    running_maes = torch.zeros(6, dtype=torch.float32, device=device)
    running_conf = torch.zeros(5, dtype=torch.float32, device=device)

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

            csi_prd = csi_predictions(logits)
            csi_prd = torch.cat([csi_prd, combine_pmi(csi_prd)[:,-1].unsqueeze(1)], dim=1)
            csi_tgt = torch.cat([csi_tgt, combine_pmi(csi_tgt)[:,-1].unsqueeze(1)], dim=1)

            running_accs += head_accuracy(csi_prd, csi_tgt)
            running_maes += head_mae(csi_prd, csi_tgt)
            running_conf += head_confidence(logits)

            running_loss += loss.item()
            n_batches += 1

    mean_loss = running_loss / n_batches
    mean_accs = (running_accs / n_batches).tolist()
    mean_maes = (running_maes / n_batches).tolist()
    mean_conf = (running_conf / n_batches).tolist()

    return mean_loss, mean_accs, mean_maes, mean_conf

def train(
        model : CategoricalDiffusionModel,
        train_dataloader : DataLoader,
        val_dataloader : DataLoader,
        optimizer : torch.optim.Optimizer,
        device : str,
        epochs : int,
        bs_number : int,
        path : str,  # path to folder where results are stored
        patience : int = None,
    ) -> None:  # dict[str, dict[str, list]]:
    model.to(device)
    # history = {
    #     "trn": {
    #         "loss": [],
    #         "accs": [],
    #         "maes": [],
    #         "time": [],
    #     },
    #     "val": {
    #         "loss": [],
    #         "accs": [],
    #         "maes": [],
    #         "time": [],
    #     }
    # }

    fields = ["ri", "cqi1", "cqi2", "i11", "i13", "pmi"]
    cols = ["loss", *["acc_"+f for f in fields], *["mae_"+f for f in fields], *["cnf_"+f for f in fields[:-1]], "time", "when"]
    
    with open(path+f"trn/bs{bs_number}.csv", "a", encoding="utf-8") as f:
        f.write(",".join(cols) + "\n")

    with open(path+f"val/bs{bs_number}.csv", "a", encoding="utf-8") as f:
        f.write(",".join(cols) + "\n")

    early_stopper = EarlyStopper(patience) if patience is not None else None

    for e in range(epochs):
        start = time.time()
        loss_trn, accs_trn, maes_trn, conf_trn = train_one_epoch(model, train_dataloader, optimizer, device)
        time_trn = time.time() - start

        start = time.time()
        loss_val, accs_val, maes_val, conf_val = evaluate(model, val_dataloader, device)
        time_val = time.time() - start

        # history["trn"]["loss"].append(loss_trn)
        # history["trn"]["accs"].append(accs_trn)
        # history["trn"]["maes"].append(maes_trn)
        # history["trn"]["time"].append(time_trn)

        # history["val"]["loss"].append(loss_val)
        # history["val"]["accs"].append(accs_val)
        # history["val"]["maes"].append(maes_val)
        # history["val"]["time"].append(time_val)

        loss_trn = round(loss_trn, ndigits=4)
        accs_trn = [round(a, ndigits=4) for a in accs_trn]
        maes_trn = [round(a, ndigits=4) for a in maes_trn]
        conf_trn = [round(a, ndigits=4) for a in conf_trn]
        time_trn = round(time_trn, ndigits=2)
        loss_val = round(loss_val, ndigits=4)
        accs_val = [round(a, ndigits=4) for a in accs_val]
        maes_val = [round(a, ndigits=4) for a in maes_val]
        conf_val = [round(a, ndigits=4) for a in conf_val]
        time_val = round(time_val, ndigits=2)
        
        with open(path+f"trn/bs{bs_number}.csv", "a", encoding="utf-8") as f:
            f.write(",".join(str(v) for v in [loss_trn, *accs_trn, *maes_trn, *conf_trn, time_trn, datetime.now()]) + "\n")

        with open(path+f"val/bs{bs_number}.csv", "a", encoding="utf-8") as f:
            f.write(",".join(str(v) for v in [loss_val, *accs_val, *maes_val, *conf_val, time_val, datetime.now()]) + "\n")
        
        print(f"Epoch {e+1}  -  T: Loss {loss_trn}, MAEs: {maes_trn} ({time_trn}s)  -  V: Loss {loss_val}, MAEs: {maes_val} ({time_val}s)")

        if early_stopper is not None and early_stopper.check(loss_val):
            print(f"Stopped training at epoch {e+1} due to early stopping.")
            break
    
    # return history
