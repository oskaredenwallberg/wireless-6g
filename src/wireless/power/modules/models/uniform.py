import torch

from wireless.power.modules.solvers import Scheduler
from wireless.power.modules.models import Model
from wireless.power.modules.simulation import State, Action

class Uniform(Model):
    def __init__(
            self,
            alpha: float,  # deficit importance
        ):
        self.alpha = alpha
        self.scheduler = Scheduler()

    def __call__(self, state: State):
        n_rb = state.rate.shape[2]
        n_ue = state.rate.shape[1]
        weights = 1.0 + self.alpha * state.deficit[None, :]
        index_rb = torch.arange(n_rb, dtype=torch.long, device=state.rate.device)
        index_pl = 3*torch.ones(n_rb, dtype=torch.long, device=state.rate.device)

        rate = weights * state.rate[
            index_pl, 
            :,
            index_rb]
        self.scheduler.solve(rate, index_rb)

        # index_rb = torch.randperm(n_rb, dtype=torch.long, device=state.rate.device)
        # index_rb = index_rb[:n_ue]
        index_pl = 3*torch.ones(n_ue, dtype=torch.long, device=state.rate.device)

        action = Action()
        action.index_rb = self.scheduler.index_rb
        action.index_pl = index_pl

        return action
