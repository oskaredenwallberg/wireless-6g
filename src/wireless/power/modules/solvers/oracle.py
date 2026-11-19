import time
import torch
import cvxpy as cp

from wireless.power.config import MAX_BS_POWER, RB


class Oracle:  # solves for global optimum, expensive!
    def __init__(self):
        self.optimum  = None
        self.solution = None
        self.status   = None
        self.time     = None

    def solve(self, rate: torch.Tensor):
        assert rate.ndim == 3, rate.ndim
        start = time.time()

        pl, ue, rb = rate.shape  # [PL, UE=(BS*RB)]
        bs = rb // RB
        rate = rate.reshape(pl*ue, rb)
        
        power = torch.arange(1, pl+1).repeat_interleave(ue)
        power = power[:, None].repeat(1, rb)
        x = cp.Variable((pl*ue, rb), boolean=True)  # knapsack binary variable

        problem = cp.Problem(
            cp.Maximize(cp.sum(cp.multiply(x, rate))),
            self.constraints(x, power, bs, pl, ue, rb)
        )

        self.optimum  = torch.tensor(problem.solve())
        assert x.value is not None, problem.status
        self.solution = torch.tensor(x.value.round().astype(int)).reshape(pl, ue, rb)  # allocation
        self.status   = problem.status
        self.time     = time.time() - start

    def constraints(
            self, 
            x: cp.Variable, power: torch.Tensor, 
            bs: int, pl: int, ue: int, rb: int
        ) -> list[cp.Constraint]:
        constraints = []
        for b in range(bs):
            x_bs =     x[:, b*RB:(b+1)*RB]  # [PL*UE, BS*RB]
            p_bs = power[:, b*RB:(b+1)*RB]
            constraints.append(cp.sum(cp.multiply(x_bs, p_bs)) <= MAX_BS_POWER)
        constraints.append(cp.sum(x , axis=0) <= 1)
        x_ = x.reshape((ue, pl*rb), order="F")
        constraints.append(cp.sum(x_, axis=1) == 1)
        return constraints
