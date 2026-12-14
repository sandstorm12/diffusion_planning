import torch
import numpy as np
import diffusion as diff
import eval_diffusion as ev
from tqdm import tqdm
from prepare_data import _sdf45
from env import task as task_module
from env import dataset, layouts


START = 1000
COUNT = 100


def _fresh_set():
    tasks, maps, occs, grids = [], [], [], []

    for seed in tqdm(range(START, START + COUNT)):
        name = layouts.random_layout(seed, 6)
        grid = task_module.grid_for(name)
        tasks.append(dataset.make_queries(name, 'test', 0, count=1)[0])
        maps.append(_sdf45(grid['occ']))
        occs.append(grid['occ'])
        grids.append(grid)

    return tasks, np.stack(maps), occs, grids


def _main():
    model = diff.TrajectoryDiffusion().to('cuda')
    model.load_state_dict(torch.load('./cache/diff_model.pt'))
    model.eval()

    tasks, maps, occs, grids = _fresh_set()
    ev._run(model, tasks, maps, occs, grids, 'fresh unseen layouts', seed=1)


if __name__ == '__main__':
    _main()
