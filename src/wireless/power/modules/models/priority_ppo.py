import torch
import torch.nn as nn
from torch.distributions import Normal

from wireless.power.modules.simulation import State
from wireless.power.config import BS, UE, RB, PL
from wireless.power.config import EPS, PL_4W

# PPO for deficient UE prioritization
# continuous priority score per UE

# blocks
# Encoder   (MLP -> GNN)
# Actor     (combined head -> scheduling / power heads)
# Critic

# training
# rollout collection
# GAE (generalized advantage estimation)
# PPO clipped loss
# optimizer updates

# TODO
# - Pooling across embeddings (instead of mean)
# - FiLM for gNB contex variables: scale, n_active, n_inactive, etc...
# - UE-wise std for exploration in Actor distribution


class Encoder(nn.Module):
    def __init__(
            self,
            embed_dim: int,
        ):
        super().__init__()
        self.d = embed_dim

        self.embedding = nn.Sequential(
            nn.Linear(6, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(self, state: State, b: int, ue_b: torch.Tensor) -> torch.Tensor:
        features = self.features(state, b, ue_b)  # [M, 6]
        emb = self.embedding(features)            # [M, D]
        return emb

    def features(self, state: State, b: int, ue_b: torch.Tensor) -> torch.Tensor:
        rate_4w = state.rate_pl[b, ue_b, :, PL_4W]  # [M, RB]
        service = state.service[ue_b]               # [M]
        deficit = state.deficit[ue_b]               # [M]

        deficit_abs = deficit.log1p()
        deficit_rel = (deficit - deficit.mean()) / (deficit.std(correction=0) + EPS)

        rate_mean = rate_4w.mean(dim=1)
        rate_max  = rate_4w.amax(dim=1)
        rate_std  = rate_4w.std(dim=1, correction=0)

        features = torch.stack([  # NOTE add more features eventually
            service,
            deficit_abs,
            deficit_rel,
            rate_mean,
            rate_max,
            rate_std,
        ], dim=1)

        return features  # [M, 6]


class Actor(nn.Module):
    def __init__(
            self,
            embed_dim: int,
            ):
        super().__init__()

        self.pool = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, 1),
        )

        self.log_std = nn.Parameter(torch.zeros(1))

    def forward(self, emb: torch.Tensor) -> Normal:  # pi_theta(a | s)  probability distributions
        mean = self.pool(emb).squeeze(-1)  # [M]
        std = self.log_std.exp()
        
        return Normal(mean, std)


class Critic(nn.Module):
    def __init__(
            self,
            embed_dim: int,
            ):
        super().__init__()

        self.value = nn.Sequential(
            nn.Linear(2 * embed_dim + 1, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, 1),
        )

    def forward(self, emb: torch.Tensor) -> torch.Tensor:
        # V_phi(s)
        m_ue, _ = emb.shape

        mean = emb.mean(dim=0)  # [D]
        max_ = emb.amax(dim=0)  # [D]
        load = emb.new_tensor([m_ue / RB])  # [1]

        context = torch.cat([mean, max_, load], dim=0)
        return self.value(context).squeeze(-1)


class PriorityPPO(nn.Module):
    def __init__(
            self,
            embed_dim: int,
            ):
        super().__init__()
        self.encoder = Encoder(embed_dim)
        self.actor   = Actor(embed_dim)
        self.critic  = Critic(embed_dim)

    def forward(self, state: State, b: int, ue_b: torch.Tensor) -> tuple[Normal, torch.Tensor]:
        emb = self.encoder(state, b, ue_b)  # [M, D]

        distr = self.actor(emb)   # [M] Gaussian distribution
        value = self.critic(emb)  # [1] scalar value

        return distr, value

    @torch.no_grad
    def act(self, state: State, b: int, ue_b: torch.Tensor):
        distr, value = self.forward(state, b, ue_b)  # [M], [1]

        z = distr.sample()              # [M]
        priority = (z - z.max()).exp()  # [M]
        log_prob = distr.log_prob(z).sum()  # [1], scalar

        return priority, z, log_prob, value


class Reward:
    def __init__(
            self,
            lamda: float = 0.02,  # educated guess for good initial value
        ):
        self.lamda = lamda

    def __call__(
            self,
            service_b: torch.Tensor,  # [M]
            deficit_b: torch.Tensor,  # [M]
            # qos_min...
        ) -> torch.Tensor:

        # Compute instantaneous deficit / deifict gain from step t instead of the accumulated?
        assert service_b.ndim == 1, service_b.ndim
        assert service_b.shape == deficit_b.shape

        throughput = service_b.sum() / RB
        penalty = deficit_b.sum() / max(1, deficit_b.numel())

        reward = throughput - self.lamda * penalty
        return reward
    

class RolloutBuffer:
    def __init__(self):
        pass


class GeneralizedAdvantageEstimation:
    def __init__(self):
        pass


class PPOTrainer:
    def __init__(self):
        pass








# - DONE Encode
# - DONE Actor
# - DONE Critic
# - TODO System integration
# - TODO Reward function
# - TODO Rollout buffer
# - TODO Advantage estimation (GAE)
# - TODO PPO optimization