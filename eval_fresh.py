import numpy as np
import torch
from tqdm import tqdm

import diffusion as diff
import eval_diffusion as ev
from prepare_data import _sdf45
from env import dataset, layouts, scoring
from env import task as task_module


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
    torch.manual_seed(1)
    model = diff.TrajectoryDiffusion().to('cuda')
    model.load_state_dict(torch.load('./cache/diff_model.pt'))
    model.eval()

    tasks, maps, occs, grids = _fresh_set()
    plans, source, count = ev._plans(model, tasks, maps, occs, grids, 'cuda')
    reference = [scoring.Plan(t.reference_path(), solver='reference') for t in tasks]
    straight = [scoring.Plan(np.stack([t.q_start, t.q_goal]), solver='straight') for t in tasks]
    print('fresh unseen layouts')
    ev._report('diffusion', plans, tasks, count)
    ev._report('reference', reference, tasks, {})
    ev._report('straight', straight, tasks, {})


if __name__ == '__main__':
    _main()
