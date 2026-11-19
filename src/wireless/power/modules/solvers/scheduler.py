import time
import torch
# from scipy.optimize import linear_sum_assignment


class Scheduler:
    def __init__(self):
        super().__init__()
        self.optimum  = None
        self.time     = None
        self.index_ue = None
        self.index_rb = None

    def solve(self, rate: torch.Tensor, index_rb: torch.Tensor):
        assert rate.ndim == 2, rate.ndim
        start = time.time()

        # index_ue, index_rb_lcl = linear_sum_assignment(rate.T, maximize=True)
        # index_rb_lcl = torch.as_tensor(index_rb_lcl, device=rate.device)
        # index_ue     = torch.as_tensor(index_ue    , device=rate.device)
        rate_best, index_ue = rate.max(dim=1)
        
        # self.optimum  = torch.sum(rate[index_rb_lcl, index_ue], dtype=torch.float64)
        self.optimum  = rate_best.sum(dtype=torch.float64)
        self.time     = time.time() - start
        self.index_ue = index_ue
        self.index_rb = index_rb  #index_rb[index_rb_lcl]
