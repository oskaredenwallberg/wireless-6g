import torch
import math
from scipy.spatial import KDTree

import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter

# Simulation environment
X_MIN, X_MAX = -200, 200
Y_MIN, Y_MAX = -150, 150

X_LEN = X_MAX - X_MIN
Y_LEN = Y_MAX - Y_MIN
UPPER = 0
LOWER = 1
RIGHT = 2
LEFT  = 3


class UETrajectoryGenerator:
    def __init__(
            self,
            timesteps: int,
            max_users: int,
            time_per_step: float = 0.25,  # s
            v_mu: float = 0.83,           # m/s, 3km/h 3GPP assumption
            v_sd: float = 0.25,           # m/s
            d_sd: float = torch.pi / 6,   # rad
            rho_lo: float = 0.9,          # user density, lower
            rho_hi: float = 0.9,          # user density, upper
            tau_cd: float = 10.0,         # s, avg cooldown time
            tau_change: float = 20.0,     # s, avg time until mobility change
            seed: int = None,
        ):
        assert 0 < timesteps <= 5000
        assert 0 < max_users <=  500
        assert time_per_step > 0.0
        assert v_mu >  0.0
        assert v_sd >= 0.0
        assert d_sd >= 0.0
        assert 0.0 <= rho_lo <= rho_hi <= 1.0
        assert tau_cd > 0.0
        assert tau_change > 0.0

        self.timesteps = timesteps
        self.max_users = max_users
        self.v_mu = v_mu
        self.v_sd = v_sd
        self.d_sd = d_sd
        self.rho_lo = rho_lo
        self.rho_hi = rho_hi
        self.tau_cd = tau_cd
        self.delta_t = time_per_step
        self.seed = seed
        self.p_change = 1.0 - math.exp(-time_per_step / tau_change)
        self.g = torch.Generator()

        if seed is not None:
            self.g.manual_seed(seed)

    def generate(
            self,
            locations: torch.Tensor,  # [11000, 2] (x, y)
            episodes: int,
        ) -> tuple[torch.Tensor, torch.Tensor]:
        assert 0 < episodes <= 200
        assert locations.shape[1] == 2, locations.shape
        frac = torch.rand(episodes, generator=self.g)
        tree = KDTree(locations.cpu().numpy())
        size = (episodes, self.timesteps, self.max_users)
        
        indices_ep = torch.empty(size, dtype=torch.int16)
        session_ep = torch.empty(size, dtype=torch.int16)

        for e in range(episodes):
            rho_e = self.rho_lo + (self.rho_hi - self.rho_lo) * frac[e].item()
            trajectory, session = self.trajectories(rho_e)
            indices = tree.query(trajectory.numpy(), k=1)[1]
            indices = torch.as_tensor(indices, dtype=torch.int16)

            indices_ep[e] = indices
            session_ep[e] = session

        return indices_ep, session_ep

    def trajectories(self, rho_e: float) -> tuple[torch.Tensor, torch.Tensor]:
        assert 0.0 <= rho_e <= 1.0, rho_e
        T = self.timesteps
        K = self.max_users

        p = self.positions(K)   # [K, 2] start
        d = self.directions(K)  # [K, 2]
        v = self.velocities(K)  # [K, 1]

        inactive = torch.rand(K, generator=self.g) > rho_e
        cooldown = torch.zeros(K, dtype=torch.long)
        if (k := inactive.sum().item()) > 0:
            cooldown[inactive] = self.cooldowns(k)

        # session buffers
        session_curr = (~inactive).to(torch.int16)  # curr id, inactive 0 or active 1,2,3,...
        session_next = session_curr + 1                  # next id to give connecting user
        
        trajectory = torch.empty((T, K, 2), dtype=torch.float)
        session = torch.empty((T, K),    dtype=torch.int16)
        trajectory[0] = p
        session[0] = session_curr
        
        for t in range(1, T):
            p[~inactive] += v[~inactive] * self.delta_t * d[~inactive]
            cooldown[inactive] -= 1
            
            leaving = ~inactive & self.out_of_bound(p)
            if (k := leaving.sum().item()) > 0:
                inactive[leaving] = True
                cooldown[leaving] = self.cooldowns(k)
                session_curr[leaving] = 0  # inactive

            entering = inactive & (cooldown <= 0)
            if (k := entering.sum().item()) > 0:
                p_enter, side = self.positions_border(k)
                p[entering] = p_enter
                d[entering] = self.directions_inward(k, side)
                v[entering] = self.velocities(k)

                inactive[entering] = False
                cooldown[entering] = 0
                session_curr[entering] = session_next[entering]
                session_next[entering] += 1

            change = torch.rand(K, generator=self.g) < self.p_change
            change &= (~inactive) & (~entering)
            if (k := change.sum().item()) > 0:
                d[change] = self.directions(k, d[change])
                v[change] = self.velocities(k)
            trajectory[t] = p
            session[t] = session_curr

        return trajectory, session

    def cooldowns(self, k: int) -> torch.Tensor:
        u = torch.rand(k, generator=self.g)
        t_cd = -self.tau_cd * torch.log1p(-u)  # inverse CDF of exponential dist.
        cd = (t_cd // self.delta_t).long() + 1
        return cd

    def out_of_bound(self, p: torch.Tensor) -> torch.Tensor:
        x = p[:, 0]
        y = p[:, 1]
        mask = (x < X_MIN) | (x > X_MAX) | (y < Y_MIN) | (y > Y_MAX)
        return mask

    def positions(self, k: int) -> torch.Tensor:
        scale = torch.tensor([[X_MAX - X_MIN, Y_MAX - Y_MIN]])
        shift = torch.tensor([[X_MIN, Y_MIN]])
        p = scale * torch.rand((k, 2), generator=self.g) + shift
        return p

    def positions_border(self, k: int) -> tuple[torch.Tensor, torch.Tensor]:
        side = torch.randint(4, size=(k,), generator=self.g)
        frac = torch.rand(k, generator=self.g)
        x = X_MIN + X_LEN * frac
        y = Y_MIN + Y_LEN * frac
        x[side == LEFT ] = X_MIN
        x[side == RIGHT] = X_MAX
        y[side == LOWER] = Y_MIN
        y[side == UPPER] = Y_MAX
        p = torch.stack([x, y], dim=1)
        return p, side

    def directions(self, k: int, d: torch.Tensor = None) -> torch.Tensor:
        if d is not None:
            rad = torch.atan2(d[:, 1], d[:, 0])
            rad += self.d_sd * torch.randn(k, generator=self.g)
        else:
            rad = 2 * torch.pi * torch.rand(k, generator=self.g)
        dx = torch.cos(rad)
        dy = torch.sin(rad)
        d = torch.stack([dx, dy], dim=1)
        return d

    def directions_inward(self, k: int, side: torch.Tensor) -> torch.Tensor:
        rad = torch.empty(k, dtype=torch.float)
        rad[side == LEFT ] = 0
        rad[side == LOWER] = torch.pi / 2
        rad[side == RIGHT] = torch.pi
        rad[side == UPPER] = 3 * torch.pi / 2
        rad += torch.pi * (torch.rand(k, generator=self.g) - 0.5)  # ±90deg
        dx = torch.cos(rad)
        dy = torch.sin(rad)
        d = torch.stack([dx, dy], dim=1)
        return d

    def velocities(self, k: int) -> torch.Tensor:
        v = self.v_mu + self.v_sd * torch.randn((k, 1), generator=self.g)
        v = v.clamp_min(0.0)
        return v

def plot_trajectories(
        trajectory: torch.Tensor,  # [T, K, 2]
        session: torch.Tensor = None, # [T, K], 0=inactive, 1,2,...=session ID
        n: int = None,
    ):
    assert trajectory.ndim == 3, trajectory.ndim
    assert trajectory.shape[2] == 2, trajectory.shape

    T, K, _ = trajectory.shape

    if session is not None:
        assert session.shape == (T, K), session.shape

    index_ue = torch.arange(K) if n is None else torch.randperm(K)[:n]
    fig, ax = plt.subplots(figsize=(6, 4))

    for i in index_ue:
        path = trajectory[:, i]

        if session is None:
            ax.plot(path[:, 0], path[:, 1], linewidth=1, alpha=0.7)
            ax.scatter(path[0, 0], path[0, 1], s=20)
            continue

        ids = session[:, i]

        for sid in ids.unique():
            if sid == 0:
                continue

            index = torch.where(ids == sid)[0]
            p = path[index]

            ax.plot(p[:, 0], p[:, 1], color="k", alpha=0.3, linewidth=1)
            ax.scatter(p[0, 0],  p[0, 1],  color="k",   alpha=0.7, s=20)
            ax.scatter(p[-1, 0], p[-1, 1], color="red", alpha=0.7, s=15)

    ax.plot(
        [X_MIN, X_MAX, X_MAX, X_MIN, X_MIN],
        [Y_MIN, Y_MIN, Y_MAX, Y_MAX, Y_MIN],
        linestyle="--", linewidth=1, c="k"
    )

    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")

    plt.show()


def movie_trajectories(
        trajectory: torch.Tensor,       # [T, K, 2]
        session: torch.Tensor,       # [T, K], 0=inactive
        filename: str = "trajectories.mp4",
        n: int = 20,
        time_per_step: float = 0.25,
        stride: int = 4,
        fps: int = 20,
    ):
    assert trajectory.ndim == 3
    assert trajectory.shape[2] == 2

    T, K, _ = trajectory.shape
    assert session.shape == (T, K)
    assert 0 < n <= K

    index_ue = torch.randperm(K)[:n]

    fig, ax = plt.subplots(figsize=(6, 4))

    lines = []
    points = []

    for _ in index_ue:
        line,  = ax.plot([], [],      color="k", alpha=0.3, linewidth=1)
        point, = ax.plot([], [], "o", color="k", markersize=4)

        lines.append(line)
        points.append(point)

    ax.plot(
        [X_MIN, X_MAX, X_MAX, X_MIN, X_MIN],
        [Y_MIN, Y_MIN, Y_MAX, Y_MAX, Y_MIN],
        linestyle="--",
        linewidth=1,
        color="k",
    )

    ax.set_xlim(X_MIN - 10, X_MAX + 10)
    ax.set_ylim(Y_MIN - 10, Y_MAX + 10)
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")

    time_text = ax.set_title("")
    frames = range(0, T, stride)

    def update(t):
        for j, i in enumerate(index_ue):
            i = i.item()
            sid = session[t, i]

            # Slot currently inactive
            if sid == 0:
                lines[j].set_data([], [])
                points[j].set_data([], [])
                continue

            # Full trajectory of current UE session
            current = session[:t+1, i] == sid
            path    = trajectory[:t+1, i][current]

            lines[j].set_data(  path[ :, 0].numpy(),  path[ :, 1].numpy())
            points[j].set_data([path[-1, 0].item()], [path[-1, 1].item()])

        time_text.set_text(f"Simulation time: {t * time_per_step:.1f} s")
        return [*lines, *points, time_text]

    animation = FuncAnimation(fig, update, frames=frames, interval=1000 / fps, blit=True)
    writer = FFMpegWriter(fps=fps, codec="h264", bitrate=3000)
    animation.save(filename, writer=writer)
    plt.close(fig)
