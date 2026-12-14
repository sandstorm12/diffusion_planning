import math

import torch
import torch.nn as nn
import torch.nn.functional as F


T = 32
STEPS = 100
HIDDEN = 128
DEPTH = 4
GRID = 45
PI = math.pi


def _betas(steps):
    s = 0.008
    x = torch.linspace(0.0, 1.0, steps + 1)
    f = torch.cos((x + s) / (1.0 + s) * PI / 2.0) ** 2
    alpha_bar = f / f[0]

    return (1.0 - alpha_bar[1:] / alpha_bar[:-1]).clamp(1e-5, 0.999)


BETAS = _betas(STEPS)
ALPHAS = 1.0 - BETAS
ALPHA_BARS = torch.cumprod(ALPHAS, dim=0)


def _time(t, dim=64):
    half = dim // 2
    index = torch.arange(half, device=t.device)
    freqs = torch.exp(-math.log(10000.0) * index / half)
    args = t.float()[:, None] * freqs[None]

    return torch.cat([torch.sin(args), torch.cos(args)], dim=1)


def _blobs(start, goal):
    n = start.shape[0]
    out = torch.zeros(n, 2, GRID, GRID, device=start.device)
    index = ((start / PI + 1.0) / 2.0 * GRID).long().clamp(0, GRID - 1)
    out[torch.arange(n, device=start.device), 0, index[:, 0], index[:, 1]] = 1.0
    index = ((goal / PI + 1.0) / 2.0 * GRID).long().clamp(0, GRID - 1)
    out[torch.arange(n, device=start.device), 1, index[:, 0], index[:, 1]] = 1.0

    return out


def condition(sdf45, start, goal):
    return torch.cat([sdf45[:, None], _blobs(start, goal)], dim=1)


class _Block(nn.Module):
    def __init__(self, hidden):
        super().__init__()

        self._norm_0 = nn.GroupNorm(8, hidden)
        self._conv_0 = nn.Conv1d(hidden, hidden, 3, padding=1)

        self._norm_1 = nn.GroupNorm(8, hidden)
        self._conv_1 = nn.Conv1d(hidden, hidden, 3, padding=1)

        self._film = nn.Linear(hidden, hidden * 2)

    def forward(self, x, c):
        scale, shift = self._film(c).chunk(2, dim=1)
        h = self._conv_0(F.gelu(self._norm_0(x)))
        h = h * (1.0 + scale[..., None]) + shift[..., None]
        h = self._conv_1(F.gelu(self._norm_1(h)))

        return x + h


class TrajectoryDiffusion(nn.Module):
    def __init__(self, hidden=HIDDEN, depth=DEPTH):
        super().__init__()

        self._cnn_0 = nn.Conv2d(3, 16, 3, stride=2, padding=1)
        self._cnn_1 = nn.Conv2d(16, 32, 3, stride=2, padding=1)

        self._map = nn.Linear(32, hidden)
        self._end = nn.Sequential(nn.Linear(4, hidden), nn.GELU())
        self._time = nn.Sequential(nn.Linear(64, hidden), nn.GELU())
        self._cond = nn.Linear(hidden * 3, hidden)

        self._in = nn.Conv1d(2 + 32 + 1, hidden, 3, padding=1)
        self._blocks = nn.ModuleList([_Block(hidden) for _ in range(depth)])
        self._out = nn.Conv1d(hidden, 2, 3, padding=1)

    def forward(self, x, cond, endpoints, t):
        f = F.gelu(self._cnn_1(F.gelu(self._cnn_0(cond))))
        grid = torch.stack([x[..., 1], x[..., 0]], dim=-1)[:, :, None, :]
        local = F.grid_sample(
            f, grid, align_corners=False, padding_mode='border'
        )
        sdf = F.grid_sample(
            cond[:, :1], grid, align_corners=False, padding_mode='border'
        )

        c = torch.cat(
            [
                self._map(f.mean((2, 3))),
                self._end(endpoints),
                self._time(_time(t)),
            ],
            dim=1,
        )
        c = self._cond(c)

        h = torch.cat(
            [x.transpose(1, 2), local.squeeze(-1), sdf.squeeze(-1)], dim=1
        )
        h = self._in(h)
        for block in self._blocks:
            h = block(h, c)

        return self._out(h).transpose(1, 2)


@torch.no_grad()
def sample(model, cond, endpoints, start, goal, steps=STEPS):
    x = torch.randn(len(start), T, 2, device=start.device)

    for step in reversed(range(steps)):
        t = torch.full(
            (len(start),), step, device=start.device, dtype=torch.long
        )
        eps = model(x, cond, endpoints, t)
        alpha = ALPHAS[step]
        alpha_bar = ALPHA_BARS[step]
        scale = (1.0 - alpha) / (1.0 - alpha_bar).sqrt()
        mean = (x - scale * eps) / alpha.sqrt()
        if step > 0:
            prev = ALPHA_BARS[step - 1]
            sigma = ((1.0 - prev) / (1.0 - alpha_bar) * (1.0 - alpha)).sqrt()
            x = mean + sigma * torch.randn_like(x)
        else:
            x = mean
        x[:, 0] = start / PI
        x[:, -1] = goal / PI

    return x * PI
