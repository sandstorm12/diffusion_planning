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


def _cosine(steps):
    s = 0.008
    x = torch.linspace(0.0, 1.0, steps + 1)
    f = torch.cos((x + s) / (1.0 + s) * PI / 2.0) ** 2
    alpha_bar = f / f[0]

    return (1.0 - alpha_bar[1:] / alpha_bar[:-1]).clamp(1e-5, 0.999)


BETAS = _cosine(STEPS)
ALPHAS = 1.0 - BETAS
ALPHA_BARS = torch.cumprod(ALPHAS, dim=0)


def _time(t, dim=64):
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device) / half)
    args = t.float()[:, None] * freqs[None]

    return torch.cat([torch.sin(args), torch.cos(args)], dim=1)


def blobs(start, goal):
    n = start.shape[0]
    out = torch.zeros(n, 2, GRID, GRID, device=start.device)
    index = ((start / PI + 1.0) / 2.0 * GRID).long().clamp(0, GRID - 1)
    out[torch.arange(n, device=start.device), 0, index[:, 0], index[:, 1]] = 1.0
    index = ((goal / PI + 1.0) / 2.0 * GRID).long().clamp(0, GRID - 1)
    out[torch.arange(n, device=start.device), 1, index[:, 0], index[:, 1]] = 1.0

    return out


def condition(sdf45, start, goal):
    return torch.cat([sdf45[:, None], blobs(start, goal)], dim=1)


class _Block(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self._norm1 = nn.GroupNorm(8, hidden)
        self._conv1 = nn.Conv1d(hidden, hidden, 3, padding=1)
        self._norm2 = nn.GroupNorm(8, hidden)
        self._conv2 = nn.Conv1d(hidden, hidden, 3, padding=1)
        self._film = nn.Linear(hidden, hidden * 2)

    def forward(self, x, c):
        scale, shift = self._film(c).chunk(2, dim=1)
        h = self._conv1(F.gelu(self._norm1(x)))
        h = h * (1.0 + scale[..., None]) + shift[..., None]
        h = self._conv2(F.gelu(self._norm2(h)))

        return x + h


class TrajectoryDiffusion(nn.Module):
    def __init__(self, hidden=HIDDEN, depth=DEPTH):
        super().__init__()
        self._map = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.GELU(),
        )
        self._map_out = nn.Linear(32, hidden)
        self._end = nn.Sequential(nn.Linear(4, hidden), nn.GELU())
        self._time = nn.Sequential(nn.Linear(64, hidden), nn.GELU())
        self._cond = nn.Linear(hidden * 3, hidden)
        self._in = nn.Conv1d(2 + 32 + 1, hidden, 3, padding=1)
        self._blocks = nn.ModuleList([_Block(hidden) for _ in range(depth)])
        self._out = nn.Conv1d(hidden, 2, 3, padding=1)

    def forward(self, x, cond, endpoints, t):
        f = self._map(cond)
        grid = torch.stack([x[..., 1], x[..., 0]], dim=-1)[:, :, None, :]
        local = F.grid_sample(f, grid, align_corners=False, padding_mode='border').squeeze(-1)
        sdf = F.grid_sample(
            cond[:, :1], grid, align_corners=False, padding_mode='border'
        ).squeeze(-1)

        c = torch.cat(
            [self._map_out(f.mean((2, 3))), self._end(endpoints), self._time(_time(t))],
            dim=1,
        )
        c = self._cond(c)

        h = self._in(torch.cat([x.transpose(1, 2), local, sdf], dim=1))
        for block in self._blocks:
            h = block(h, c)

        return self._out(h).transpose(1, 2)


def _project(x, phi, margin, scale):
    with torch.enable_grad():
        point = x.detach().requires_grad_(True)
        grid = torch.stack([point[..., 1], point[..., 0]], dim=-1)[:, :, None, :]
        value = F.grid_sample(phi, grid, align_corners=False, padding_mode='border')
        cost = (F.relu(margin - value.squeeze(-1).squeeze(-1)) ** 2).sum()
        grad, = torch.autograd.grad(cost, point)

    return (x - scale * grad).detach()


@torch.no_grad()
def sample(model, cond, endpoints, start, goal, phi=None, margin=0.02, scale=1.0, steps=STEPS):
    device = start.device
    x = torch.randn(start.shape[0], T, 2, device=device)

    for step in reversed(range(steps)):
        t = torch.full((start.shape[0],), step, device=device, dtype=torch.long)
        eps = model(x, cond, endpoints, t)
        alpha = ALPHAS[step]
        alpha_bar = ALPHA_BARS[step]
        mean = (x - (1.0 - alpha) / (1.0 - alpha_bar).sqrt() * eps) / alpha.sqrt()
        if phi is not None:
            mean = _project(mean, phi, margin, scale)
        if step > 0:
            prev = ALPHA_BARS[step - 1]
            sigma = ((1.0 - prev) / (1.0 - alpha_bar) * (1.0 - alpha)).sqrt()
            x = mean + sigma * torch.randn_like(x)
        else:
            x = mean
        x[:, 0] = start / PI
        x[:, -1] = goal / PI

    return x * PI
