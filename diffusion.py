import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# TODO: I don't fully understand this
def _time(t, dim=64, STEPS=100):
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * \
                      torch.arange(half, device=t.device) / half)
    args = (t.float() * 1000.0 / STEPS)[:, None] * freqs[None]

    return torch.cat([torch.sin(args), torch.cos(args)], dim=1)


def _film(x, emb, layer):
    scale, shift = layer(emb)[:, :, None].chunk(2, dim=1)

    return x * (1.0 + scale) + shift


def _betas(steps=100):
    s = .008
    x = torch.linspace(0.0, 1.0, steps + 1)
    f = torch.cos((x + s) / (1.0 + s) * torch.pi / 2.0) ** 2
    alpha_bar = f / f[0] # TODO: Don't understand this part

    return (1.0 - alpha_bar[1:] / alpha_bar[:-1]).clamp(1e-5, 0.999)

BETAS = _betas()
ALPHAS = 1.0 - BETAS
ALPHA_BARS = torch.cumprod(ALPHAS, dim=0)


# TODO: didn't understand this
def noise(x, t, alpha_bars=ALPHA_BARS):
    alpha_bar = alpha_bars.to(x.device)[t][:, None, None]
    noise = torch.randn_like(x).float()

    noisy_angles = (alpha_bar.sqrt() * x + (1.0 - alpha_bar).sqrt() * noise).float()

    return noisy_angles, noise


class DiffusionPlanner(nn.Module):
    def __init__(self):
        super().__init__()

        self._cv_0 = nn.Conv1d(2, 32, 3, stride=2, padding=1)
        self._cv_1 = nn.Conv1d(32, 64, 3, stride=2, padding=1)
        self._cv_2 = nn.Conv1d(64, 128, 3, stride=2, padding=1)

        self._ct_2 = nn.ConvTranspose1d(128, 64, 4, stride=2, padding=1)
        self._ct_1 = nn.ConvTranspose1d(64 * 2, 32, 4, stride=2, padding=1)
        self._ct_0 = nn.ConvTranspose1d(32 * 2, 2, 4, stride=2, padding=1)

        self._film_cv0 = nn.Linear(64, 32 * 2)
        nn.init.zeros_(self._film_cv0.weight)
        nn.init.zeros_(self._film_cv0.bias)
        self._film_cv1 = nn.Linear(64, 64 * 2)
        nn.init.zeros_(self._film_cv1.weight)
        nn.init.zeros_(self._film_cv1.bias)
        self._film_cv2 = nn.Linear(64, 128 * 2)
        nn.init.zeros_(self._film_cv2.weight)
        nn.init.zeros_(self._film_cv2.bias)
        self._film_ct2 = nn.Linear(64, 64 * 2)
        nn.init.zeros_(self._film_ct2.weight)
        nn.init.zeros_(self._film_ct2.bias)
        self._film_ct1 = nn.Linear(64, 32 * 2)
        nn.init.zeros_(self._film_ct1.weight)
        nn.init.zeros_(self._film_ct1.bias)
        self._film_ct0 = nn.Linear(64, 2 * 2)
        nn.init.zeros_(self._film_ct0.weight)
        nn.init.zeros_(self._film_ct0.bias)

        self._gn_cv0 = nn.GroupNorm(8, 32)
        self._gn_cv1 = nn.GroupNorm(8, 64)
        self._gn_cv2 = nn.GroupNorm(8, 128)
        self._gn_ct2 = nn.GroupNorm(8, 64)
        self._gn_ct1 = nn.GroupNorm(8, 32)

        self._ln_task_0 = nn.Linear(4, 64)
        self._ln_task_1 = nn.Linear(64, 64)

        self._occ_cv0 = nn.Conv2d(1, 16, 3, stride=2, padding=1)
        self._occ_cv1 = nn.Conv2d(16, 32, 3, stride=2, padding=1)
        self._occ_cv2 = nn.Conv2d(32, 64, 3, stride=2, padding=1)
        self._occ_pool = nn.AdaptiveAvgPool2d((8, 8))

        self._gn_occ_0 = nn.GroupNorm(8, 16)
        self._gn_occ_1 = nn.GroupNorm(8, 32)
        self._ln_occ_0 = nn.Linear(64 * 8 * 8, 64)
        self._ln_occ_1 = nn.LayerNorm(64)

    def _occupancy(self, occ):
        x = F.gelu(self._gn_occ_0(self._occ_cv0(occ)))
        x = F.gelu(self._gn_occ_1(self._occ_cv1(x)))
        x = F.gelu(self._occ_cv2(x))
        x = self._occ_pool(x).flatten(1)
        x = F.gelu(self._ln_occ_0(x))
        x = self._ln_occ_1(x)

        return x

    def _task(self, start, goal, reach=2):
        task_emb = torch.cat([start, goal], dim=1) / reach
        task_emb = F.gelu(self._ln_task_0(task_emb))
        task_emb = self._ln_task_1(task_emb)

        return task_emb

    def forward(self, x, t, start, goal, occ):
        t_emb = _time(t)
        task_emb = self._task(start, goal)
        occ_emb = self._occupancy(occ)

        emb = t_emb + task_emb + occ_emb

        x0 = F.gelu(self._gn_cv0(self._cv_0(x)))
        x0 = _film(x0, emb, self._film_cv0)
        x1 = F.gelu(self._gn_cv1(self._cv_1(x0)))
        x1 = _film(x1, emb, self._film_cv1)
        x2 = F.gelu(self._gn_cv2(self._cv_2(x1)))
        x2 = _film(x2, emb, self._film_cv2)

        x3 = F.gelu(self._gn_ct2(self._ct_2(x2)))
        x3 = _film(x3, emb, self._film_ct2)
        x4 = F.gelu(self._gn_ct1(self._ct_1(torch.concat((x3, x1), dim=1))))
        x4 = _film(x4, emb, self._film_ct1)
        x5 = self._ct_0(torch.concat((x4, x0), dim=1))
        x5 = _film(x5, emb, self._film_ct0)

        return x5


@torch.no_grad()
def sample(planner, start, goal, occ):
    x = torch.randn(len(start), 2, 32, device=start.device)
    frac = torch.linspace(0.0, 1.0, x.shape[2], device=start.device)
    line = start[:, :, None] + frac * (goal - start)[:, :, None]
    low = line * math.pi - math.pi
    high = line * math.pi + math.pi
    span = line * math.pi

    for step in reversed(range(len(ALPHAS))):
        ts = torch.full(
            (len(start),), step, device=start.device, dtype=torch.long
        )
        eps = planner(x, ts, start, goal, occ)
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
        x = x.clamp(low, high)
        x[:, :, 0] = span[:, :, 0]
        x[:, :, -1] = span[:, :, -1]

    return x


if __name__ == "__main__":
    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = 'cpu'

    planner = DiffusionPlanner()
    planner.to(device)

    total_params = sum(p.numel() for p in planner.parameters())
    print("Model size: {}".format(total_params))

    random_tensor = torch.rand((64, 2, 32)).to(device)
    random_t = torch.randint(100, (64,)).to(device)
    rand_start = (torch.rand((64, 2)) * 4 - 2).to(device)
    rand_goal = (torch.rand((64, 2)) * 4 - 2).to(device)
    rand_occ = ((torch.rand((64, 1, 360, 360)) > .5) * 1.0).to(device)

    output = planner(random_tensor, random_t, rand_start, rand_goal, rand_occ)

    print("Output", output.shape)