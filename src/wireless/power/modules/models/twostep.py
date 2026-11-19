import torch

from wireless.power.modules.solvers import Allocator, Scheduler
from wireless.power.modules.models  import Model
from wireless.power.modules.simulation import State, Action


class TwoStep(Model):
    def __init__(
            self,
            alpha: float,  # deficit importance
        ):
        self.alpha = alpha
        self.scheduler = Scheduler()
        self.allocator = Allocator()

    def __call__(self, state: State):
        n_rb = state.rate.shape[2]
        weights = 1.0 + self.alpha * state.deficit[None, :]
        index_rb = torch.arange(n_rb, dtype=torch.long, device=state.rate.device)
        index_pl = 3*torch.ones(n_rb, dtype=torch.long, device=state.rate.device)

        rate = weights * state.rate[
            index_pl, 
            :, 
            index_rb]
        self.scheduler.solve(rate, index_rb)

        rate = weights * state.rate[
            :, 
            self.scheduler.index_ue, 
            self.scheduler.index_rb
            ]
        self.allocator.solve(rate, self.scheduler.index_rb)

        action = Action()
        action.index_rb = self.allocator.index_rb
        action.index_pl = self.allocator.index_pl

        return action
