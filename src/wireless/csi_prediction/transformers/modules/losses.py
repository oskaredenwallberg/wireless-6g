import torch
import torch.nn.functional as F
import torch.nn as nn
import math


# Implement Earth-Mover's Distance (EMD) - CDF loss
# Implement 

# Losses:
# - CE + label smoothing    Cross Entropy Loss
# - EO  (MAE)               Expected Ordinal Loss
# - EMD (CDF)               Earth Mover's Distance Loss
# - PCE                     Proximity Cross Entropy Loss

class CrossEntropyLoss(nn.Module):
    def __init__(
            self,
            label_smoothing: float,
            ):
        super().__init__()
        assert 0 <= label_smoothing <= 1.0, label_smoothing
        self.label_smoothing = label_smoothing

    def forward(self, logits: list[torch.Tensor], labels: torch.Tensor) -> torch.Tensor:
        # logits : list[K] of [B*T, C]
        # labels :            [B*T, K]
        K = labels.size(1)
        assert labels.dtype == torch.long, labels.dtype
        assert labels.ndim == 2, labels.ndim
        assert len(logits) == K, (labels.shape, len(logits))

        losses = []
        for k in range(K):
            logits_k = logits[k]
            labels_k = labels[:,k]
            loss_k = nn.functional.cross_entropy(logits_k, labels_k, label_smoothing=self.label_smoothing) # / math.log(logits_k.size(-1))
            losses.append(loss_k / len(logits_k[0]))
        
        return losses


class ExpectedOrdinalLoss(nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, logits: list[torch.Tensor], labels: torch.Tensor) -> torch.Tensor:
        # logits : list[K] of [B*T, C]
        # labels :            [B*T, K]
        K = labels.size(1)
        assert labels.dtype == torch.long, labels.dtype
        assert labels.ndim == 2, labels.ndim
        assert len(logits) == K, (labels.shape, len(logits))

        losses = []
        for k in range(K):
            logits_k = logits[k]
            probas_k  = logits_k.softmax(dim=1)
            C      = logits_k.size(1)
            
            labels_k   = labels[:, k].to(dtype=logits_k.dtype)  # [B*T,]
            ordinals_k = torch.arange(C, dtype=logits_k.dtype, device=logits_k.device)

            expected_ord_k = (ordinals_k * probas_k).sum(dim=1)  # [B*T,]
            loss_k = (expected_ord_k - labels_k).abs().mean() / (C-1)
            losses.append(loss_k)
        
        return losses


class EarthMoversDistanceLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, logits: list[torch.Tensor], labels: torch.Tensor) -> torch.Tensor:
        # logits : list[K] of [B*T, C]
        # labels :            [B*T, K]
        K = labels.size(1)
        assert labels.dtype == torch.long, labels.dtype
        assert labels.ndim == 2, labels.ndim
        assert len(logits) == K, (labels.shape, len(logits))

        losses = []
        for k in range(K):
            logits_k = logits[k]
            probas_k = logits_k.softmax(dim=1)
            C = logits_k.size(1)
            onehot_k = F.one_hot(labels[:, k], num_classes=C).to(dtype=logits_k.dtype, device=logits_k.device)

            cdf_probas_k = torch.cumsum(probas_k, dim=1)  # [B*T, C]
            cdf_labels_k = torch.cumsum(onehot_k, dim=1)  # [B*T, C]

            loss_k = (cdf_probas_k - cdf_labels_k).abs().mean() / (C-1)
            losses.append(loss_k)
        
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
        self.distance_matricies = [
            self.distance_matrix(k[j], wrap[j], device) 
            for j in range(self.n_fields)
        ]
        self.proximity_matricies = [
            self.proximity_matrix(k[j], tau[j], wrap[j], device) 
            for j in range(self.n_fields)
        ]

    def distance_matrix(self, k: int, wrap: bool, device: torch.device):
        f_prox = lambda i, j: min(abs(i-j), k - abs(i-j)) if wrap else abs(i-j)
        prox_matrix = torch.tensor(
            [[f_prox(i,j) for j in range(k)] for i in range(k)],
            device=device
        ).float()
        return prox_matrix

    def proximity_matrix(self, k: int, tau: float, wrap: bool, device: torch.device):
        f_prox = lambda i, j: min(abs(i-j), k - abs(i-j)) if wrap else abs(i-j)
        prox_matrix = torch.tensor(
            [[-f_prox(i,j) / (tau + 1e-8) for j in range(k)] for i in range(k)],
            device=device
        ).exp().float()
        return prox_matrix / prox_matrix.sum(dim=1, keepdim=True)
    
    def forward(self, logits: list[torch.Tensor], labels: torch.Tensor) -> torch.Tensor:
        # logits : list[K] of [B*T, C]
        # labels :            [B*T, K]
        assert len(logits) == labels.size(-1) == self.n_fields, (len(labels), logits.shape)

        losses = []
        for j in range(self.n_fields):
            proximities_j = self.proximity_matricies[j]
            proba_j = proximities_j[labels[:, j]]
            loss_j = F.cross_entropy(logits[j], proba_j) / math.log(self.k[j])
            losses.append(loss_j)
        
        return losses
        


# def azi_loss(azi_prd: torch.Tensor, azi_tgt: torch.Tensor) -> torch.Tensor:
#     assert azi_prd.ndim == azi_tgt.ndim == 2, (azi_prd.ndim, azi_tgt.ndim)
#     assert azi_prd.size(1) == azi_tgt.size(1) == 2, (azi_prd.shape, azi_tgt.shape)
#     assert azi_prd.dtype == azi_tgt.dtype == torch.float32, (azi_prd.dtype, azi_tgt.dtype)

#     azi_prd = azi_prd.div(azi_prd.norm(dim=-1, keepdim=True) + 1e-8)
#     azi_tgt = azi_tgt.div(azi_tgt.norm(dim=-1, keepdim=True) + 1e-8)

#     delta_cos = (azi_prd * azi_tgt).sum(dim=1)
#     return 0.5 * (1.0 - delta_cos.mean())



# def ce_loss(
#         logits: list[torch.Tensor], 
#         labels: torch.Tensor, 
#         label_smoothing: float
#     ) -> torch.Tensor:
#     assert labels.dtype == torch.long, labels.dtype
#     assert labels.ndim == 2, labels.ndim
#     assert labels.size(1) == len(logits), (labels.shape, len(logits))

#     losses = []
#     for k in range(labels.size(1)):
#         logits_k = logits[k]
#         labels_k = labels[:,k]
#         loss_k = nn.functional.cross_entropy(logits_k, labels_k, label_smoothing=label_smoothing) # / math.log(logits_k.size(-1))
#         losses.append(loss_k / len(logits_k[0]))
    
#     return losses

