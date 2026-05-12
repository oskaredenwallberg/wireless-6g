import torch
from wireless.csi_prediction.config import component_split

class LinearCSI:
    def __init__(
            self, 
            gamma: float
            ):
        self.gamma = gamma

    def fit(self, trn: torch.Tensor) -> None:
        # 5 CSI prediction heads, one per indicator
        # Combine all features for each head      
        # Store per-head parameters
        src, tgt, cnd = trn.split(component_split, dim=1) # [5, 5, 12]
        x = torch.cat([src, cnd], dim=1)
        y = tgt - src
        self.mu = x.mean(dim=0, keepdim=True)
        self.sd = x.std( dim=0, keepdim=True).clamp_min(1e-8)
        x = (x - self.mu) / self.sd

        # [RI, CQI1, CQI2, i11, i13]
        I_t = torch.eye(x.size(-1))  # [17, 17]
        self.theta = torch.linalg.solve(x.T @ x + self.gamma * I_t, x.T @ y)  # [17, 5]

    def predict(self, tst: torch.Tensor) -> torch.Tensor:
        # Use per-head parameters to predict each of the fields
        src, _, cnd = tst.split(component_split, dim=1) # [5, 5, 12]
        x = torch.cat([src, cnd], dim=1)
        x = (x - self.mu) / self.sd
        prd: torch.Tensor = src + x @ self.theta

        clamp_max = torch.tensor([3,15,15,23,4])
        clamp_min = torch.tensor([0,0,0,0,0])
        prd = prd.clamp(clamp_min, clamp_max)
        return prd.round()

# NOTE Much better at predicting residual than target directly

