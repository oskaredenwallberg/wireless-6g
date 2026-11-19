import seaborn as sns
import matplotlib.pyplot as plt

import torch
from scipy.spatial import KDTree

# Simulation environment
X_MIN, X_MAX = -200, 200
Y_MIN, Y_MAX = -150, 150


class EpisodeGenerator:
    def __init__(
            self,
            episodes: int,
            timesteps: int,
            users: int,
            seed: int,
        ):
        assert 0 < users <= 500 , users
        assert 0 < timesteps <= 5000, timesteps
        assert 0 < episodes <= 1000, episodes
        self.E = episodes
        self.T = timesteps
        self.N = users
        self.seed = seed
        self.g = torch.Generator()

        if seed is not None:
            self.g.manual_seed(seed)

    def generate(
            self,
            locations: torch.Tensor  # [11000, 2] (x, y)
        ) -> torch.Tensor:
        tree = KDTree(locations.cpu().numpy())
        episodes = torch.empty((self.E, self.T, self.N), dtype=torch.int16)

        for e in range(self.E):
            xy = self.random_lines().numpy()
            _, index = tree.query(xy, k=1)
            indices = torch.as_tensor(index, dtype=torch.long)
            episodes[e] = indices.reshape(self.T, self.N)

        return episodes

    def random_lines(
            self
        ) -> torch.Tensor:
        scale = torch.tensor([[X_MAX - X_MIN, Y_MAX - Y_MIN]])
        shift = torch.tensor([[X_MIN, Y_MIN]])

        xy0 = scale * torch.rand((self.N, 2), generator=self.g) + shift
        xy1 = scale * torch.rand((self.N, 2), generator=self.g) + shift

        lines = torch.empty((self.T, self.N, 2))
        for i in range(self.N):
            xpath = torch.linspace(start=xy0[i, 0], end=xy1[i, 0], steps=self.T)
            ypath = torch.linspace(start=xy0[i, 1], end=xy1[i, 1], steps=self.T)
            lines[:, i, 0] = xpath
            lines[:, i, 1] = ypath

        lines = lines.reshape(-1, 2)
        return lines

# TODO
# - add parameter for velocity
# - make direction explicit
# - perhasp simulate that some UE enter / leave during simulation
# - non-linear paths
# - make paths uniformly spread across sim area, currently biased toward centre

# class PathGenerator:
#     def __init__(
#             self,
#             T: int = 1000,  # timesteps
#             N: int = 100,   # num users
#             seed: int = None,
#             ):
#         assert 0 < N <= 500 , N
#         assert 0 < T <= 5000, T
#         self.T = T
#         self.N = N
#         self.seed = seed
#         self.g = torch.Generator()

#         if seed is not None:
#             self.g.manual_seed(seed)

#         self.paths:   torch.Tensor = None  # [T, N, 2] linear paths
#         self.indices: torch.Tensor = None  # [T, N] ue sample indices

#     def generate(self, locations: torch.Tensor):
#         # locations : [11000, 2] (x, y)
#         self.paths   = self.__linear_paths()
#         self.indices = self.__nearest_indices(locations)

#     def __linear_paths(self) -> torch.Tensor:
#         scale = torch.tensor([[X_MAX - X_MIN, Y_MAX - Y_MIN]])
#         shift = torch.tensor([[X_MIN, Y_MIN]])

#         # 1. select start points randomly within simulation environment
#         xy0 = scale * torch.rand((self.N, 2), generator=self.g) + shift

#         # 2. select end points randomly within simulation environment
#         xy1 = scale * torch.rand((self.N, 2), generator=self.g) + shift

#         # 3. linearly interpolate between start and end points
#         paths = torch.empty((self.T, self.N, 2))
#         for i in range(self.N):
#             xpath = torch.linspace(start=xy0[i, 0], end=xy1[i, 0], steps=self.T)
#             ypath = torch.linspace(start=xy0[i, 1], end=xy1[i, 1], steps=self.T)
#             paths[:, i, 0] = xpath
#             paths[:, i, 1] = ypath

#         return paths

#     def __nearest_indices(self, locations: torch.Tensor) -> torch.Tensor:
#         # 4. construct kd tree and flatten data
#         tree = KDTree(locations.cpu().numpy())
#         xy = self.paths.reshape(-1, 2).cpu().numpy()

#         # 5. draw the indices measured nearest to current position
#         _, index = tree.query(xy, k=1)
#         indices = torch.as_tensor(index, dtype=torch.long)
#         indices = indices.reshape(self.T, self.N)

#         return indices

#     def plot_paths(self, n: int = None):
#         assert self.paths is not None
#         index_ue = torch.arange(self.N) if n is None else torch.randperm(self.N, generator=self.g)[:n] 

#         fig = plt.figure(figsize=(4,3))
#         ax = fig.add_subplot(111)
#         for i in index_ue:
#             example_path = self.paths[:, i, :]
#             sns.scatterplot(ax=ax, x=example_path[:, 0], y=example_path[:, 1], size=0.5, legend=False)
#         ax.set_xlabel("")
#         ax.set_ylabel("")
#         ax.set_ylim(ymin=Y_MIN, ymax=Y_MAX)
#         ax.set_xlim(xmin=X_MIN, xmax=X_MAX)
#         plt.show()
