import time
import torch
from pathlib import Path
from torch.utils.cpp_extension import load
from wireless.power.config import MAX_BS_POWER, RB, PL

# file = "src/wireless/power/modules/solvers/allocator.cpp"
file = Path(__file__).with_suffix(".cpp")

load(
    name="allocator_cpp",
    sources=[file],
    extra_cflags=["-O3"],
    verbose=True,
    is_python_module=False,
)

class Allocator:
    @staticmethod
    def solve(rate: torch.Tensor) -> torch.Tensor:
        return torch.ops.pars.allocate_mckp(rate)  # C++ optimized solver implementation

    @staticmethod
    def solve_verify(rate: torch.Tensor) -> torch.Tensor:
        assert rate.ndim == 2, rate.ndim
        assert rate.shape == (RB, PL), rate.shape
        device = rate.device
        n_rb, n_pl = rate.shape

        assert n_rb <= MAX_BS_POWER, (n_rb, MAX_BS_POWER)

        capacity = min(MAX_BS_POWER - n_rb, n_rb * (n_pl - 1))

        dp = torch.full((capacity+1,), -torch.inf, dtype=rate.dtype, device=device)
        dp[0] = 0
        choice = torch.empty((n_rb, capacity+1), dtype=torch.int8, device=device)
        q = torch.arange(n_pl      , device=device)[:, None]
        c = torch.arange(capacity+1, device=device)[None, :]
        previous = c - q
        valid = previous >= 0
        previous = previous.clamp_min(0)

        for i in range(n_rb):
            candidate = dp[previous] + rate[i, :, None]
            candidate = candidate.masked_fill(~valid, -torch.inf)
            dp, best_q = candidate.max(dim=0)
            choice[i] = best_q.to(torch.int8)

        c = dp.argmax()
        index_pl = torch.empty(n_rb, dtype=torch.long, device=device)

        for i in range(n_rb - 1, -1, -1):
            qi = choice[i, c]
            index_pl[i] = qi
            c -= qi

        return index_pl






# BREAK APART INTO SMALLER HELPER METHODS


# depr. - used before when index_rb could contain RBs from multiple BSs.
# class Allocator:
#     def __init__(self):
#         self.optimum  = None
#         self.status   = None
#         self.time     = None
#         self.index_pl = None
#         self.index_rb = None

#     def solve(self, rate: torch.Tensor, index_rb: torch.Tensor):
#         assert rate.ndim == 2, rate.ndim
#         start = time.perf_counter()

#         pl, n = rate.shape  # [PL, active pairs]

#         index_rb = index_rb.to(rate.device)
#         index_bs = index_rb // RB
#         index_pl = torch.empty(n, dtype=torch.long, device=rate.device)

#         # BSs are completely independent
#         for b in torch.unique(index_bs):
#             idx = torch.where(index_bs == b)[0]
#             index_pl[idx] = self._solve_bs(rate[:, idx], MAX_BS_POWER)

#         self.index_pl = index_pl
#         self.index_rb = index_rb

#         # Evaluate chosen allocation directly
#         self.optimum = torch.sum(rate[index_pl, torch.arange(n, device=rate.device)], dtype=torch.float64)
#         self.status = "optimal"
#         self.time = time.perf_counter() - start

#     @staticmethod
#     def _solve_bs(rate: torch.Tensor, budget: int) -> torch.Tensor:
#         pl, n = rate.shape
#         assert n <= budget, (n, budget)

#         capacity = min(budget - n, n * (pl - 1))
#         dp = torch.full((capacity + 1,), -torch.inf, dtype=rate.dtype, device=rate.device)
#         dp[0] = 0
#         choice = torch.empty((n, capacity + 1), dtype=torch.int8, device=rate.device)
#         q = torch.arange(pl, device=rate.device)[:, None]
#         c = torch.arange(capacity + 1, device=rate.device)[None, :]
#         previous = c - q
#         valid = previous >= 0
#         previous = previous.clamp_min(0)

#         for i in range(n):
#             candidate = dp[previous] + rate[:, i, None]
#             candidate = candidate.masked_fill(~valid, -torch.inf)
#             dp, best_q = candidate.max(dim=0)
#             choice[i] = best_q.to(torch.int8)

#         c = dp.argmax()
#         index_pl = torch.empty(n, dtype=torch.long, device=rate.device)

#         for i in range(n - 1, -1, -1):
#             qi = choice[i, c]
#             index_pl[i] = qi
#             c -= qi

#         return index_pl