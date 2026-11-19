import torch
import time
from wireless.power.modules.solvers import Allocator
from wireless.power.modules.simulation import State, Action
from wireless.power.config import BS, UE, RB, PL


class SystemPARS:
    def __init__(
            self,
            n_bs: int,
        ):
        self.n_bs = n_bs
        self.edge = Edge(n_iter=20, alpha=0.2, tol=10)
        self.gnbs = [gNB(b) for b in range(n_bs)]

        self.time_edge: float = None
        self.time_gnbs: float = None

    def update_edge(self, state: State):
        t0 = time.perf_counter()
        self.edge.schedule(state.rate_wb)  # [N]
        t1 = time.perf_counter()
        self.time_edge = t1 - t0

    def update_gnbs(self, state: State):
        device = state.rate_pl.device
        n_bs, n_ue, n_rb, n_pl = state.rate_pl.shape
        assert n_bs == self.n_bs, n_bs
        assert n_rb == RB, n_rb
        assert n_pl == PL, n_pl
        assert self.edge.serving_bs is not None

        runtimes = []
        ue = torch.arange(n_ue, device=device)  # [N]
        rb = torch.arange(n_rb, device=device)  # [RB]

        for b, gnb in enumerate(self.gnbs):
            ue_b = ue[self.edge.serving_bs == b]  # [M]

            t0 = time.perf_counter()
            gnb.schedule(state.rate_pl[b, ue_b, :, 3], ue_b)    # [ M, RB], [M]
            gnb.allocate(state.rate_pl[b, gnb.serving_ue, rb])  # [RB, PL]
            t1 = time.perf_counter()

            runtimes.append(t1 - t0)
        
        self.time_gnbs = max(runtimes)

    def get_action(self) -> Action:
        assert self.edge.serving_bs is not None
        assert all(gnb.serving_ue is not None for gnb in self.gnbs)
        assert all(gnb.serving_pl is not None for gnb in self.gnbs)
        device = self.edge.serving_bs.device
        n_rb = RB
        k = self.n_bs * n_rb

        index_bs = torch.empty(k, dtype=torch.long, device=device)
        index_ue = torch.empty(k, dtype=torch.long, device=device)
        index_rb = torch.empty(k, dtype=torch.long, device=device)
        index_pl = torch.empty(k, dtype=torch.long, device=device)

        rb = torch.arange(n_rb, device=device)  # [RB]

        for b, gnb in enumerate(self.gnbs):
            s = slice(b * n_rb, (b+1) * n_rb)
            index_bs[s] = b
            index_ue[s] = gnb.serving_ue
            index_rb[s] = rb
            index_pl[s] = gnb.serving_pl

        action = Action(index_bs, index_ue, index_rb, index_pl)

        return action


class Edge:
    def __init__(
            self,
            n_iter: int,     # 20
            alpha:  float,   # 0.2
            tol: int,        # 10
        ):
        assert n_iter > 0, n_iter
        assert alpha >= 0, alpha
        assert tol   >= 0, tol
        self.n_iter = n_iter
        self.alpha  = alpha
        self.tol    = tol

        self.serving_bs: torch.Tensor = None  # [N] BS-UE

    def schedule(
            self,
            rate_wb: torch.Tensor,  # [BS, N]
        ):
        device = rate_wb.device
        n_bs, n_ue = rate_wb.shape

        even = n_ue / n_bs  # num UE if evenly split between BSs, can be float
        cost = torch.zeros(n_bs, device=device)
        scale = rate_wb.mean()

        for i in range(self.n_iter):  # NOTE watch out for oscillation / hysteresis with BS assignments
            score = rate_wb - cost[:, None]
            serving_bs = score.argmax(dim=0)
            load = torch.bincount(serving_bs, minlength=n_bs).float()

            if (load - even).abs().sum() <= self.tol:
                break

            # alpha = self.max_alpha / (1 + 0.1 * i)  # schedule alpha for better convergence??
            cost += self.alpha * scale * (load - even) / even
            cost -= cost.mean()

        self.serving_bs = serving_bs


class gNB:
    def __init__(
            self,
            b: int,
        ):
        self.b = b
        self.serving_ue: torch.Tensor = None  # [RB] UE-RB
        self.serving_pl: torch.Tensor = None  # [RB] PL-RB

    def schedule(
            self,
            rate_rb: torch.Tensor,  # [M , RB]
            ue_b:    torch.Tensor,  # [M]
        ):
        device = rate_rb.device
        m_ue, n_rb = rate_rb.shape

        # PPO     NOTE proxy   -> actor(state)
        priority = torch.ones(m_ue, device=device)

        score = priority[:, None] * rate_rb
        self.serving_ue = ue_b[score.argmax(dim=0)]  # [RB]

    def allocate(
            self,
            rate_pl: torch.Tensor,  # [RB, PL] NOTE pretend PDCT performs this!
        ):
        self.serving_pl = Allocator.solve(rate_pl)
