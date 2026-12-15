import os
import lmdb
import torch
import pickle
import numpy as np

from tqdm import tqdm
from diffusion import noise
from diffusion import DiffusionPlanner
from torch.utils.data import random_split
from torch.utils.data import Dataset, DataLoader, ConcatDataset


CHECKPOINT = './cache/diffusion_planner.pt'


def downsample(angles, count=32):
    angles = np.asarray(angles)

    steps = np.linalg.norm(np.diff(angles, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(steps)])
    t = np.linspace(0.0, s[-1], count)

    points = [np.interp(t, s, angles[:, i]) for i in range(2)]
    points = np.stack(points, axis=1)

    return points


def upsample(angles, limit=0.149):
    angles = np.asarray(angles)
    
    steps = np.linalg.norm(np.diff(angles, axis=0), axis=1)
    total = steps.sum()
    count = int(np.ceil(total / limit)) + 1
    s = np.concatenate([[0.0], np.cumsum(steps)])
    t = np.linspace(0.0, s[-1], count)

    points = [np.interp(t, s, angles[:, i]) for i in range(2)]
    points = np.stack(points, axis=1)

    return points


class LayoutDataset(Dataset):
    def __init__(self, dataset):
        self._dataset = dataset

        self._start = np.array([item[3][0] for item in dataset]) / np.pi
        self._goal = np.array([item[3][-1] for item in dataset]) / np.pi
        self._occ = np.array([item[2] for item in dataset])
        self._angles = np.array([downsample(item[3]) for item in dataset])

    def __len__(self):
        return len(self._dataset)

    def __getitem__(self, key):
        start = torch.tensor(self._start[key]).float()
        goal = torch.tensor(self._goal[key]).float()
        occ = torch.tensor(self._occ[key]).unsqueeze(0)
        angles = torch.tensor(self._angles[key]).permute((1, 0))

        return start, goal, occ, angles


def _load_dataset(dataset_path):
    database = lmdb.open(dataset_path,
                        readonly=True,
                        lock=False,)

    dataset = []
    with database.begin() as txn:
        for _, value in txn.cursor():
            value = pickle.loads(value)
            start = value[0]
            goal = value[1]
            occ = value[2]
            angles = value[4]

            dataset.append((start, goal, occ, angles))

    return dataset


def _train(planner, dataloader, device='cpu', epochs=1500):
    planner = planner.to(device)
    optim = torch.optim.Adam(planner.parameters(), lr=0.0001)
    criterion = torch.nn.MSELoss()

    os.makedirs(os.path.dirname(CHECKPOINT), exist_ok=True)

    pbar = tqdm(range(epochs))

    losses = []
    for epoch in pbar:
        for start, goal, occ, angles in dataloader:
            start = start.to(device)
            goal = goal.to(device)
            occ = occ.to(device).float()
            angles = angles.to(device)

            ts = torch.randint(0, 100, (len(start),),
                               device=device, dtype=torch.long)

            noisy_angles, noise_t = noise(angles, ts)

            output = planner(noisy_angles, ts, start, goal, occ)

            loss = criterion(output, noise_t)

            optim.zero_grad()
            loss.backward()
            optim.step()

            losses.append(loss.item())

        pbar.set_description(f"Loss: {np.mean(losses):.4f}")

        torch.save(
            {
                'model': planner.state_dict(),
                'optim': optim.state_dict(),
                'epoch': epoch,
                'loss': float(np.mean(losses)),
            },
            CHECKPOINT,
        )
            


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # device = 'cpu'

    dataset_raw = _load_dataset('dataset/astar.lmdb')

    dataset = LayoutDataset(dataset_raw)
    train, test = random_split(dataset, [.8, 0.2])

    loader_train = DataLoader(train, batch_size=32,
                              shuffle=True, num_workers=4)
    loader_test = DataLoader(test, batch_size=32,
                             shuffle=True, num_workers=4)

    planner = DiffusionPlanner().to(device)

    _train(planner, loader_train, device)

