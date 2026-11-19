import torch

class State:
    service:   torch.Tensor
    deficit:   torch.Tensor

    rate_pl:   torch.Tensor  # [BS, UE, RB, PL] = [5, 11000, 100, 10]
    rate_wb:   torch.Tensor  # [BS, UE]         = [5, 11000]

    # possibly add later on
    position:  torch.Tensor
    velocity:  torch.Tensor
    direction: torch.Tensor


class Action:
    def __init__(
            self,
            index_bs: torch.Tensor,  # [K]
            index_ue: torch.Tensor,  # [K]
            index_rb: torch.Tensor,  # [K]
            index_pl: torch.Tensor,  # [K]
        ):
        assert index_bs.ndim == 1, index_bs.ndim
        assert index_ue.ndim == 1, index_ue.ndim
        assert index_rb.ndim == 1, index_rb.ndim
        assert index_pl.ndim == 1, index_pl.ndim

        n = index_bs.shape[0]
        assert index_ue.shape[0] == n, index_ue.shape
        assert index_rb.shape[0] == n, index_rb.shape
        assert index_pl.shape[0] == n, index_pl.shape

        self.index_bs = index_bs
        self.index_ue = index_ue
        self.index_rb = index_rb
        self.index_pl = index_pl


class Environment:
    def __init__(
            self,
            rate:  torch.Tensor,  
            episodes: torch.Tensor,  # [E, T, N]
            qos_min:  float,
            ):
        assert episodes.ndim == 3, episodes.ndim
        self.rate_pl  = rate                      # [BS, UE, RB, PL] = [5, 11000, 100, 10]
        self.rate_wb  = rate[..., 3].mean(dim=2)  # [BS, UE]         = [5, 11000]
        self.episodes = episodes.to(rate.device)
        self.qos_min  = qos_min
        
        self.E, self.T, self.N = episodes.shape
        self.service    = torch.zeros(self.E, self.T+1, self.N, device=rate.device)
        self.deficit    = torch.zeros(self.E, self.T+1, self.N, device=rate.device)
        self.throughput = torch.zeros(self.E, self.T+1        , device=rate.device)
        self.runtime    = torch.zeros(self.E, self.T+1        , device=rate.device)

    def get(self, e:int, t:int) -> State:
        assert e < self.E, e
        assert t < self.T, t
        index = self.episodes[e, t]
        state = State()
        state.service = self.service[e, t]
        state.deficit = self.deficit[e, t]
        state.rate_pl = self.rate_pl[:, index]  # [BS, N, RB, PL]
        state.rate_wb = self.rate_wb[:, index]  # [BS, N]
        return state
    
    def put(self, e:int, t:int, action:Action, runtime:float):
        assert e < self.E, e
        assert t < self.T, t
        
        rate = self.rate_pl[
            action.index_bs,
            self.episodes[e, t][action.index_ue],
            action.index_rb,
            action.index_pl,
        ]
        st = torch.zeros(self.N, device=self.rate_pl.device)
        st = st.scatter_add(0, action.index_ue, rate)
        dt = torch.clamp(self.deficit[e, t] + self.qos_min - st, min=0.0)

        self.service[e, t+1]    = st
        self.deficit[e, t+1]    = dt
        self.throughput[e, t+1] = st.mean()
        self.runtime[e, t+1]    = runtime

    def reset(self):
        self.service.zero_()
        self.deficit.zero_()
        self.throughput.zero_()
        self.runtime.zero_()

    def __str__(self):
        string = ""
        string += f"Mean time:    {self.runtime[:, 1:].mean()*1000:7.4f} ms  \n"
        string += f"Mean rate:    {self.throughput[:, 1:].mean():7.4f} Mbps/UE\n"
        string += f"Mean deficit: {self.deficit[:, 1:].mean():7.4f} Mbps/UE\n"
        string += f"Max  deficit: {self.deficit[:, 1:].max() :7.4f} Mbps/UE\n"
        string += f"Min  QoS: {self.qos_min}"
        return string



# rate : [PL, UE, BSRB] = [10, 11000, 500]
# index_ue = episodes[t]
# rate[:, index_ue, :] [PL, N, BSRB]
# model(rate[:, index_ue, :]) -> index_pl, index_rb
# rate[index_pl, index_ue, index_rb]
