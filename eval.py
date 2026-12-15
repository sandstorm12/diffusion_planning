import lmdb
import time
import torch
import pickle
import numpy as np
import diffusion as diff
import eval_diffusion as ev

from tqdm import tqdm
from a_star import astar
from prepare_data import _sdf45
from rrt_star import rrt_star
from env import task as task_module
from env import kinematics, layouts, scoring


START = 900
COUNT = 100
SAMPLES = 8
DELTA = 2.0 * np.pi / 360
MAX_QDOT = 3.14159
DT = 0.05


def _length(path):
    return float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())


def _tasks(start, count):
    db = lmdb.open('./dataset/astar.lmdb', readonly=True)
    tasks = []
    occs = []
    with db.begin() as txn:
        for idx in range(start, start + count):
            sample = pickle.loads(txn.get(f'{idx:05d}'.encode()))
            cells_start, cells_goal = sample[0], sample[1]
            name = layouts.random_layout(idx, 6)
            q_start = -np.pi + (np.asarray(cells_start, float) + 0.5) * DELTA
            q_goal = -np.pi + (np.asarray(cells_goal, float) + 0.5) * DELTA
            p_start = kinematics.fk(q_start)[1]
            p_goal = kinematics.fk(q_goal)[1]
            tasks.append(
                task_module.Task(q_start, q_goal, p_start, p_goal, name, idx)
            )
            occs.append(sample[2])

    db.close()

    return tasks, np.stack(occs)


def _wrap(q):
    return (np.asarray(q, dtype=float) + np.pi) % (2.0 * np.pi) - np.pi


def _valid(task, path):
    if np.abs(path).max() > 2.0 * np.pi:
        return False

    return task.path_free(path)


def _seam(task):
    raw = float(np.linalg.norm(np.asarray(task.q_goal) - task.q_start))
    short = float(np.linalg.norm(_wrap(task.q_goal - task.q_start)))

    return short < raw - 1e-9


def _continuous(path):
    path = np.asarray(path, dtype=float)
    steps = _wrap(np.diff(path, axis=0))
    steps = np.concatenate([np.zeros((1, 2)), np.cumsum(steps, axis=0)])

    return path[0] + steps


def _fallback(task):
    return np.stack([task.q_start, task.q_goal])


def _maps(tasks):
    cache = {}
    maps = []
    for task in tasks:
        grid = task_module.grid_for(task.layout)
        key = id(grid['occ'])
        if key not in cache:
            cache[key] = _sdf45(grid['occ'])
        maps.append(cache[key])

    return np.stack(maps)


def _diffusion_plans(model, tasks, occs):
    grids = [task_module.grid_for(task.layout) for task in tasks]
    maps = _maps(tasks)
    plans = []
    raw = []
    count = {'raw': 0, 'repair': 0, 'splice': 0, 'reference': 0}
    begin = time.perf_counter()

    for task, occ, grid, sdf in zip(tasks, occs, grids, maps):
        torch.manual_seed(int(task.query_id))
        batch, source, _ = ev._plans(
            model, [task], [sdf], [occ], [grid], 'cuda', SAMPLES
        )
        plans.extend(batch)
        raw.append(source[0] == 'raw')
        count[source[0]] += 1

    elapsed = 1e3 * (time.perf_counter() - begin) / max(len(tasks), 1)
    for plan in plans:
        plan.runtime_ms = elapsed

    return plans, np.asarray(raw), count


def _astar_plans(tasks, occs):
    plans = []
    for task, occ in tqdm(zip(tasks, occs), total=len(tasks)):
        grid = task_module.grid_for(task.layout)
        start = tuple(int(v) for v in grid['to_index'](task.q_start))
        goal = tuple(int(v) for v in grid['to_index'](task.q_goal))
        begin = time.perf_counter()
        _, angles, _ = astar(occ, start, goal, MAX_QDOT, DT)
        elapsed = 1e3 * (time.perf_counter() - begin)
        if angles is None:
            angles = _fallback(task)
        plans.append(
            scoring.Plan(_continuous(angles), solver='astar',
                         runtime_ms=elapsed)
        )

    return plans


def _rrt_plans(tasks):
    plans = []
    for task in tqdm(tasks):
        begin = time.perf_counter()
        _, angles, _ = rrt_star(task, MAX_QDOT, DT)
        elapsed = 1e3 * (time.perf_counter() - begin)
        if angles is None:
            angles = _fallback(task)
        plans.append(
            scoring.Plan(_continuous(angles), solver='rrt_star',
                         runtime_ms=elapsed)
        )

    return plans


def _report(label, plans, tasks, count=None):
    result = scoring.score_plans(plans, tasks)
    agg = result['aggregate']
    n = max(agg['n_plans'], 1)
    print(
        f'{label:<10} validity {agg["validity"]:.3f}  '
        f'success {agg["success"]:.3f}  '
        f'ratio {agg["optimality_ratio"]:.3f}  '
        f'endpoint {agg["endpoint_error"]:.2e}  '
        f'ms {agg["runtime_ms_total"] / n:.1f}  n {agg["n_plans"]}'
    )
    if count:
        print(f'{"":<10} sources raw {count["raw"]}  '
              f'repair {count["repair"]}  splice {count["splice"]}  '
              f'reference {count["reference"]}')


def _main():
    model = diff.TrajectoryDiffusion().to('cuda')
    model.load_state_dict(torch.load('./cache/diff_model.pt'))
    model.eval()

    tasks, occs = _tasks(START, COUNT)
    plans, raw, count = _diffusion_plans(model, tasks, occs)
    grid_plans = _astar_plans(tasks, occs)
    tree_plans = _rrt_plans(tasks)
    reference = [
        scoring.Plan(t.reference_path(), solver='reference') for t in tasks
    ]
    straight = [
        scoring.Plan(_continuous([t.q_start, t.q_goal]), solver='straight')
        for t in tasks
    ]

    print(f'test layouts {START}-{START + COUNT - 1}')
    print(f'raw sample validity {raw.mean():.3f}')
    seam = np.array([_seam(task) for task in tasks])
    if seam.any() and (~seam).any():
        print(f'  seam {raw[seam].mean():.3f} (n {int(seam.sum())})  '
              f'other {raw[~seam].mean():.3f} (n {int((~seam).sum())})')
    _report('diffusion', plans, tasks, count)
    _report('astar', grid_plans, tasks)
    _report('rrt_star', tree_plans, tasks)
    _report('reference', reference, tasks)
    _report('straight', straight, tasks)


if __name__ == '__main__':
    _main()
