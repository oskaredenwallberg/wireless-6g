import torch
import torch.nn as nn
import torch.functional as F
from scipy.stats import Normal

from wireless.power.modules.solvers import Scheduler, Allocator
from wireless.power.modules.simulation import State, Action
from wireless.power.config import EPS

# PPO for deficient UE prioritization
# continuous priority score per UE

# blocks
# Encoder   (MLP -> GNN)
# Actor     (combined head -> scheduling / power heads)
# Critic
# Decoder

# training
# rollout collection
# GAE (generalized advantage estimation)
# PPO clipped loss
# optimizer updates


class Encoder(nn.Module):
    def __init__(
            self,
            embed_dim: int,  # embedding dimension
            ):
        super().__init__()
        self.d = embed_dim
        self.embedding = nn.Sequential(
            nn.Linear(12, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(self, state: State) -> torch.Tensor:
        rate = state.rate           # [PL, N, BSRB]
        service = state.service     # [N]
        deficit = state.deficit     # [N]

        rate = rate.permute(1, 0, 2).amax(dim=2)  # [N, PL]
        deficit = deficit.log1p()           # [N]  keep on similar scale as other features

        features = torch.concat([           # [N, PL+2]
            rate,
            service[:, None],
            deficit[:, None]
        ], dim=1)
        # features = (features - features.mean(dim=0)) / (features.std(dim=0) + EPS)  # NOTE add back later if needed

        emb = self.embedding(features)      # [N, D]
        return emb


class Actor(nn.Module):
    def __init__(
            self,
            ):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # pi_theta(a | s)  probability distributions
        return x


class Critic(nn.Module):
    def __init__(
            self,
            ):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class Decoder:
    def __init__(
            self,
            ):
        self.allocator = Allocator()
        self.scheduler = Scheduler()

    def __call__(self, state: State, priority: torch.Tensor) -> Action:
        ...


class PriorityPPO(nn.Module):
    def __init__(
            self,
            ):
        super().__init__()
        self.encoder = Encoder()
        self.actor   = Actor()
        self.critic  = Critic()
        self.decoder = Decoder()
