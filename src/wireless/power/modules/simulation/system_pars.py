import torch
import time
from wireless.power.modules.solvers import Allocator
from wireless.power.modules.simulation import State, Action
from wireless.power.config import BS, UE, RB, PL
from wireless.power.config import PL_4W
from wireless.power.config import device


class SystemPARS:
    def __init__(
            self,
            n_bs: int,
        ):
        self.n_bs = n_bs
        self.n_rb = RB
        self.edge = Edge(n_iter=20, alpha=0.2, tol=10)
        self.gnbs = [gNB(b) for b in range(n_bs)]

        self.time_assoc: float = None  # edge
        self.time_alloc: float = None  # gnbs
        self.time_sched: float = None  # gnbs

    def edge_associate(self, state: State):
        t0 = time.perf_counter()
        self.edge.schedule(state.rate_wb, state.session)  # [K]
        t1 = time.perf_counter()
        self.time_assoc = t1 - t0

    def gnbs_schedule(self, state: State):
        n_ue = state.rate_pl.shape[1]
        assert state.rate_pl.shape == (BS, n_ue, RB, PL)
        assert self.edge.bs is not None

        valid = self.valid_ue(state)
        runtimes = []

        for b, gnb in enumerate(self.gnbs):
            ue_b = self.edge.ue[(self.edge.bs == b) & valid]

            if ue_b.numel() == 0:
                gnb.ue      = torch.empty(0, dtype=torch.long,  device=device)
                gnb.session = torch.empty(0, dtype=torch.int16, device=device)
                runtimes.append(0.0)
                continue

            rate_4w = state.rate_pl[b, ue_b, :, PL_4W]
            session_b = state.session[ue_b]

            t0 = time.perf_counter()
            gnb.schedule(rate_4w=rate_4w, ue_b=ue_b, session_b=session_b)
            t1 = time.perf_counter()
            runtimes.append(t1 - t0)

        self.time_sched = max(runtimes)

    def gnbs_allocate(self, state: State):
        n_ue = state.rate_pl.shape[1]
        assert state.rate_pl.shape == (BS, n_ue, RB, PL)
        runtimes = []

        for b, gnb in enumerate(self.gnbs):
            assert gnb.ue is not None

            if gnb.ue.numel() == 0:
                gnb.pl = torch.zeros(self.n_rb, dtype=torch.long, device=device)
                runtimes.append(0.0)
                continue

            valid_b = self.valid_rb(state, b)
            rate_pl = state.rate_pl[b, gnb.ue, gnb.rb, :]  # [RB, PL]
            rate_pl[~valid_b] = 0.0

            t0 = time.perf_counter()
            gnb.allocate(rate_pl=rate_pl)
            t1 = time.perf_counter()
            runtimes.append(t1 - t0)

        self.time_alloc = max(runtimes)

    def get_action(self, state: State) -> Action:
        assert self.edge.bs is not None
        assert all(gnb.ue is not None for gnb in self.gnbs)
        assert all(gnb.pl is not None for gnb in self.gnbs)
        
        shape = (self.n_bs, self.n_rb)

        ue    = torch.empty(shape, dtype=torch.long, device=device)
        pl    = torch.empty(shape, dtype=torch.long, device=device)
        valid = torch.zeros(shape, dtype=torch.bool, device=device)

        for b, gnb in enumerate(self.gnbs):
            if gnb.ue.numel() == 0:
                continue

            ue[b] = gnb.ue
            pl[b] = gnb.pl
            valid[b] = self.valid_rb(state, b)

        index_bs, index_rb = torch.where(valid)

        return Action(
            index_bs=index_bs,
            index_ue=ue[valid],
            index_rb=index_rb,
            index_pl=pl[valid],
        )

    def valid_ue(self, state: State) -> torch.Tensor:
        return state.active & (self.edge.session == state.session)

    def valid_rb(self, state: State, b: int) -> torch.Tensor:
        gnb = self.gnbs[b]
        ue_b = gnb.ue

        valid = self.valid_ue(state)[ue_b]
        valid &= self.edge.bs[ue_b] == b
        valid &= gnb.session == state.session[ue_b]

        return valid

    

class Edge:
    def __init__(
            self,
            n_iter: int,    # 20
            alpha: float,   # 0.2
            tol: int,       # 10
        ):
        assert n_iter > 0, n_iter
        assert alpha >= 0, alpha
        assert tol   >= 0, tol
        self.n_iter = n_iter
        self.alpha  = alpha
        self.tol    = tol

        self.bs: torch.Tensor = None  # [K] BS indicies for each UE
        self.ue: torch.Tensor = None  # [K]
        self.session: torch.Tensor = None  # [K]

    def schedule(
            self,
            rate_wb:    torch.Tensor,  # [BS, K]
            session: torch.Tensor,  # [K]
        ):
        active = session > 0
        rate = rate_wb[:, active]
        n_bs, n_ue = rate_wb.shape
        n_active = rate.shape[1]

        self.bs = - torch.ones(n_ue, dtype=torch.long, device=device)
        self.ue = torch.arange(n_ue, dtype=torch.long, device=device)
        self.session = session.clone()

        if n_active == 0:
            return

        mean = n_active / n_bs  # num active UE evenly split between BSs
        cost = torch.zeros(n_bs, device=device)
        scale = rate.mean()

        for _ in range(self.n_iter):  # NOTE watch out for oscillation / hysteresis with BS assignments
            bs = torch.argmax(rate - cost[:, None], dim=0)
            load = torch.bincount(bs, minlength=n_bs).float()

            if (load - mean).abs().sum() <= self.tol:
                break

            # alpha = self.max_alpha / (1 + 0.1 * i)  # schedule alpha for better convergence??
            cost += self.alpha * scale * (load - mean) / mean
            cost -= cost.mean()

        self.bs[active] = bs


class gNB:
    def __init__(
            self,
            b: int,
        ):
        self.b = b
        self.ue: torch.Tensor = None  # [RB] UE-RB
        self.rb = torch.arange(RB, dtype=torch.long, device=device)
        self.pl: torch.Tensor = None  # [RB] PL-RB
        self.session: torch.Tensor = None  # [RB]

    def schedule(
            self,
            rate_4w:   torch.Tensor,  # [M , RB]
            ue_b:      torch.Tensor,  # [M]
            session_b: torch.Tensor,  # [M]
        ):
        m_ue, n_rb = rate_4w.shape

        # PPO     NOTE proxy   -> actor(state)
        priority = torch.ones(m_ue, device=device)
        score = priority[:, None] * rate_4w

        winner = score.argmax(dim=0)

        self.ue = ue_b[winner]  # [RB]
        self.session = session_b[winner]  # [RB]

    def allocate(
            self,
            rate_pl: torch.Tensor,  # [RB, PL] NOTE pretend PDCT performs this!
        ):
        self.pl = Allocator.solve(rate_pl)
