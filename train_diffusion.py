import torch
import numpy as np
import diffusion as diff
import torch.nn.functional as F

from tqdm import tqdm


TRAIN = 800
VAL = 100
STEPS = 20000
BATCH = 128
LR = 2e-4
SEED = 0


def _load():
    raw = np.load('./cache/diff_data.npz')
    keys = ('angles', 'start', 'goal', 'sdf45')

    return {key: torch.from_numpy(raw[key]) for key in keys}


def _batch(data, idx, device):
    angles = data['angles'][idx].to(device) / diff.PI
    start = data['start'][idx].to(device)
    goal = data['goal'][idx].to(device)
    sdf45 = data['sdf45'][idx].to(device)

    return angles, start, goal, sdf45


def _flip(angles, start, goal, mask):
    angles = torch.where(mask[:, None, None], angles.flip(1), angles)
    swapped = torch.where(mask[:, None], goal, start)
    goal = torch.where(mask[:, None], start, goal)

    return angles, swapped, goal


def _noise_loss(model, angles, start, goal, sdf45):
    cond = diff.condition(sdf45, start, goal)
    endpoints = torch.cat([start / diff.PI, goal / diff.PI], dim=1)
    t = torch.randint(0, diff.STEPS, (angles.shape[0],), device=angles.device)
    noise = torch.randn_like(angles)
    alpha_bar = diff.ALPHA_BARS.to(angles.device)[t][:, None, None]
    x = alpha_bar.sqrt() * angles + (1.0 - alpha_bar).sqrt() * noise

    return F.mse_loss(model(x, cond, endpoints, t), noise)


def _main():
    torch.manual_seed(SEED)
    data = _load()
    device = 'cuda'
    model = diff.TrajectoryDiffusion().to(device)
    total = sum(p.numel() for p in model.parameters())
    print(f'Total parameters: {total:,}')

    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    rng = np.random.default_rng(SEED)
    val_idx = torch.arange(TRAIN, TRAIN + VAL)

    for step in tqdm(range(STEPS)):
        idx = torch.from_numpy(rng.integers(0, TRAIN, BATCH))
        angles, start, goal, sdf45 = _batch(data, idx, device)
        mask = torch.rand(BATCH, device=device) < 0.5
        angles, start, goal = _flip(angles, start, goal, mask)

        loss = _noise_loss(model, angles, start, goal, sdf45)
        opt.zero_grad()
        loss.backward()
        opt.step()

        if step % 250 == 0:
            model.eval()
            with torch.no_grad():
                val_loss = _noise_loss(model, *_batch(data, val_idx, device))
            model.train()
            print(
                f'step {step}  loss {loss.item():.4f}  '
                f'val {val_loss.item():.4f}'
            )

    torch.save(model.state_dict(), './cache/diff_model.pt')


if __name__ == '__main__':
    _main()
