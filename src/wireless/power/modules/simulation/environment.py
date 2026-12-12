import torch
from wireless.power.config import BS, RB, PL
from wireless.power.config import PL_4W
from wireless.power.config import device


class State:
    def __init__(
            self,
            service: torch.Tensor,  # [K]
            deficit: torch.Tensor,  # [K]
            session: torch.Tensor,  # [K]
            rate_pl: torch.Tensor,  # [BS, K, RB, PL] = [5, K, 100, 10]
            rate_wb: torch.Tensor,  # [BS, K]         = [5, K]
            # position:  torch.Tensor  # NOTE possibly add later on
            # velocity:  torch.Tensor
            # direction: torch.Tensor
        ):
        assert service.ndim == 1, service.ndim
        assert deficit.ndim == 1, deficit.ndim

        k = service.shape[0]
        assert deficit.shape == (k,), deficit.shape
        assert session.shape == (k,), session.shape
        assert rate_pl.shape == (BS, k, RB, PL), rate_pl.shape
        assert rate_wb.shape == (BS, k        ), rate_wb.shape

        self.service = service
        self.deficit = deficit
        self.session = session
        self.rate_pl = rate_pl
        self.rate_wb = rate_wb

    @property
    def active(self):
        return self.session > 0


class Action:
    def __init__(
            self,
            index_bs: torch.Tensor,  # [A]
            index_ue: torch.Tensor,  # [A]
            index_rb: torch.Tensor,  # [A]
            index_pl: torch.Tensor,  # [A]
        ):
        assert index_bs.ndim == 1
        assert index_ue.ndim == 1
        assert index_rb.ndim == 1
        assert index_pl.ndim == 1

        a = index_bs.shape[0]
        assert index_ue.shape == (a,)
        assert index_rb.shape == (a,)
        assert index_pl.shape == (a,)

        self.index_bs = index_bs
        self.index_ue = index_ue
        self.index_rb = index_rb
        self.index_pl = index_pl


class Environment:
    def __init__(
            self,
            rate_pl: torch.Tensor,  # [BS, UE, RB, PL]
            indices_ep: torch.Tensor,  # [E, T, K]
            session_ep: torch.Tensor,  # [E, T, K]
            qos_min: float,
            ):
        assert rate_pl.ndim == 4, rate_pl.ndim
        assert indices_ep.ndim == 3, indices_ep.ndim
        assert session_ep.shape == indices_ep.shape

        self.rate_pl = rate_pl                          # [BS, UE, RB, PL] = [5, 11000, 100, 10]
        self.rate_wb = rate_pl[..., PL_4W].mean(dim=2)  # [BS, UE]         = [5, 11000]

        self.indices_ep = indices_ep.to(device)  # [E, T, K], keep int16
        self.session_ep = session_ep.to(device)  # [E, T, K], keep int16
        self.qos_min = qos_min

        self.E, self.T, self.K = indices_ep.shape

        self.service    = torch.zeros(self.E, self.T, self.K, device=device)
        self.deficit    = torch.zeros(self.E, self.T, self.K, device=device)
        self.throughput = torch.zeros(self.E, self.T        , device=device)
        self.runtime    = torch.zeros(self.E, self.T        , device=device)

    def get(self, e:int, t:int) -> State:
        assert 0 <= e < self.E, e
        assert 0 <= t < self.T, t

        session = self.session_ep[e, t]         # [K]
        indices = self.indices_ep[e, t].long()  # [K]
        service_prev = torch.zeros(self.K, device=device)  # [K]
        deficit_prev = torch.zeros(self.K, device=device)  # [K]
        if t > 0:
            valid = self.valid_session(e, t)
            service_prev[valid] = self.service[e, t-1, valid]
            deficit_prev[valid] = self.deficit[e, t-1, valid]

        return State(
            service=service_prev,
            deficit=deficit_prev,
            session=session,
            rate_pl=self.rate_pl[:, indices],  # [BS, K, RB, PL]
            rate_wb=self.rate_wb[:, indices],  # [BS, K]
        )
    
    def put(self, e:int, t:int, action:Action, runtime:float):
        assert 0 <= e < self.E, e
        assert 0 <= t < self.T, t
        n_bs, _, n_rb, _ = self.rate_pl.shape

        session = self.session_ep[e, t]
        indices = self.indices_ep[e, t].long()
        rate_pl = self.rate_pl[action.index_bs, indices[action.index_ue], action.index_rb, action.index_pl]
        
        service = torch.zeros(self.K, device=device)
        service.scatter_add_(0, action.index_ue, rate_pl)
        
        deficit_prev = torch.zeros(self.K, device=device)
        if t > 0:
            valid = self.valid_session(e, t)
            deficit_prev[valid] = self.deficit[e, t-1, valid]
        deficit = torch.clamp(deficit_prev + self.qos_min - service, min=0.0)
        
        active = session > 0
        assert active[action.index_ue].all()  # triggers if contains disconnected users
        
        self.service[e, t, active] = service[active]
        self.deficit[e, t, active] = deficit[active]
        self.throughput[e, t] = service.sum() / (n_bs * n_rb)

        self.runtime[e, t] = runtime

    def valid_session(self, e, t) -> torch.Tensor:
        assert t > 0, t
        session = self.session_ep[e, t]
        active = session > 0
        same   = session == self.session_ep[e, t-1]
        valid = active & same
        return valid

    def reset(self):
        self.service.zero_()
        self.deficit.zero_()
        self.throughput.zero_()
        self.runtime.zero_()

    def __str__(self):
        active = self.session_ep > 0
        active_t = active.any(dim=2)

        string = ""
        string += f"Mean time:    {self.runtime.mean()*1000:7.4f} ms  \n"
        string += f"Mean rate:    {self.throughput[active_t].mean():7.4f} Mbps/RB\n"
        string += f"Mean deficit: {self.deficit[active].mean():7.4f} Mbps/RB\n"
        string += f"Max  deficit: {self.deficit[active].max() :7.4f} Mbps/RB\n"
        string += f"Min  QoS: {self.qos_min}"
        return string
