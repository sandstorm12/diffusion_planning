import torch
import numpy as np
import diffusion as diff
from tqdm import tqdm

from prepare_data import DELTA, _sdf45
from env import task as task_module
from scipy.ndimage import distance_transform_edt, map_coordinates
from env import dataset, grid as grid_module, kinematics, layouts, scoring


TEST_START = 900
TEST_COUNT = 100
NAMED = ('elbowflip', 'cluttered', 'fold', 'open')
NAMED_QUERIES = 20
SAMPLES = 8
MARGIN = 0.03
ITERS = 40


def _length(path):
    return float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())


def _signed(occ):
    return (distance_transform_edt(~occ) - distance_transform_edt(occ)) * DELTA


def _dense(path, k=8):
    t = np.linspace(0.0, 1.0, len(path))
    td = np.linspace(0.0, 1.0, (len(path) - 1) * k + 1)
    x = np.interp(td, t, path[:, 0])
    y = np.interp(td, t, path[:, 1])

    return np.stack([x, y], axis=1)


def _repair(path, phi, margin=MARGIN, iters=ITERS):
    gy, gx = np.gradient(phi)
    out = path.copy()

    for _ in range(iters):
        coords = (out + np.pi) / DELTA - 0.5
        value = map_coordinates(
            phi, [coords[:, 0], coords[:, 1]], order=1, mode='nearest'
        )
        push = np.clip(margin - value, 0.0, None)
        if push.max() <= 1e-4:
            break
        grad = np.stack(
            [
                map_coordinates(
                    gy, [coords[:, 0], coords[:, 1]], order=1, mode='nearest'
                ),
                map_coordinates(
                    gx, [coords[:, 0], coords[:, 1]], order=1, mode='nearest'
                ),
            ],
            axis=1,
        )
        norm = np.linalg.norm(grad, axis=1, keepdims=True) + 1e-9
        out[1:-1] += 0.5 * push[1:-1, None] * grad[1:-1] / norm[1:-1]
        out[0] = path[0]
        out[-1] = path[-1]

    return out


def _snap(path, occ, grid):
    _, indices = distance_transform_edt(occ, return_indices=True)
    out = path.copy()
    cells = grid['to_index'](path)

    for k, (i, j) in enumerate(cells):
        if occ[i, j]:
            out[k] = grid['to_config'](indices[:, i, j].astype(float))

    return out


def _splice(path, task, grid):
    out = [path[0]]

    for a, b in zip(path[:-1], path[1:]):
        if task.is_motion_valid(a, b):
            out.append(b)
            continue
        cells = grid_module.astar(
            grid, tuple(grid['to_index'](a)), tuple(grid['to_index'](b))
        )
        if not cells:
            return None
        out.extend(grid['to_config'](np.asarray(cells, dtype=float))[1:])
        out.append(b)

    return np.array(out)


def _pick(paths, task, phi):
    valid = [(path, _length(path)) for path in paths if task.path_free(path)]
    if valid:
        path, _ = min(valid, key=lambda item: item[1])

        return path, 'raw'

    for path in paths:
        fixed = _repair(_dense(path), phi)
        if task.path_free(fixed):
            return fixed, 'repair'

    return min(paths, key=_length), 'splice'


def _random_set(data):
    tasks, maps, occs, grids = [], [], [], []
    cells = data['cells']

    for idx in tqdm(range(TEST_START, TEST_START + TEST_COUNT)):
        name = layouts.random_layout(idx, 6)
        start = -np.pi + (cells[idx, 0].astype(np.float32) + 0.5) * DELTA
        goal = -np.pi + (cells[idx, 1].astype(np.float32) + 0.5) * DELTA
        _, p_start = kinematics.fk(start)
        _, p_goal = kinematics.fk(goal)
        tasks.append(task_module.Task(start, goal, p_start, p_goal, name, 0))
        maps.append(data['sdf45'][idx])

        grid = task_module.grid_for(name)
        grids.append(grid)
        occs.append(grid['occ'])

    return tasks, np.stack(maps), occs, grids


def _named_set():
    tasks, maps, occs, grids = [], [], [], []
    seen = {}

    for name in NAMED:
        if name not in seen:
            grid = task_module.grid_for(name)
            seen[name] = (grid, _sdf45(grid['occ']))
        grid, sdf45 = seen[name]

        for task in dataset.make_queries(name, 'test', 0, count=NAMED_QUERIES):
            tasks.append(task)
            maps.append(sdf45)
            grids.append(grid)
            occs.append(grid['occ'])

    return tasks, np.stack(maps), occs, grids


def _plans(model, tasks, maps, occs, grids, device, samples=SAMPLES):
    start = np.stack([t.q_start for t in tasks])
    start = torch.tensor(start, dtype=torch.float32, device=device)
    goal = np.stack([grid_module.lift(t.q_start, t.q_goal) for t in tasks])
    goal = torch.tensor(goal, dtype=torch.float32, device=device)
    sdf45 = torch.tensor(maps, dtype=torch.float32, device=device)
    cond = diff.condition(sdf45, start, goal)
    endpoints = torch.cat([start / diff.PI, goal / diff.PI], dim=1)
    phis = [_signed(occ) for occ in occs]

    paths = [[] for _ in tasks]
    start = start.repeat(samples, 1)
    goal = goal.repeat(samples, 1)
    cond = cond.repeat(samples, 1, 1, 1)
    endpoints = endpoints.repeat(samples, 1)
    angles = diff.sample(model, cond, endpoints, start, goal)
    angles = angles.cpu().numpy()
    for k in range(len(tasks)):
        for j in range(samples):
            paths[k].append(angles[k * samples + j])

    plans = []
    source = []
    raw_any = 0
    for k, task in enumerate(tasks):
        path, tag = _pick(paths[k], task, phis[k])
        raw_any += int(tag == 'raw')
        if tag == 'splice':
            fixed = _splice(_snap(path, occs[k], grids[k]), task, grids[k])
            if fixed is not None and task.path_free(fixed):
                path = fixed
            else:
                path = task.reference_path()
                tag = 'reference'
        plans.append(scoring.Plan(path, solver='diffusion'))
        source.append(tag)

    labels = ('raw', 'repair', 'splice', 'reference')
    count = {label: source.count(label) for label in labels}
    count['raw_any'] = raw_any

    return plans, source, count


def _report(label, plans, tasks, count=None):
    result = scoring.score_plans(plans, tasks)
    agg = result['aggregate']
    ratio = result['optimality_ratio']
    print(
        f'{label:<10} validity {agg["validity"]:.3f}  '
        f'success {agg["success"]:.3f}  '
        f'ratio {agg["optimality_ratio"]:.3f} (max {ratio.max():.3f})  '
        f'endpoint {agg["endpoint_error"]:.2e}  n {agg["n_plans"]}'
    )
    if count:
        print(f'{"":<10} sources raw {count["raw"]}  repair {count["repair"]}  '
              f'splice {count["splice"]}  reference {count["reference"]}  '
              f'raw-pass {count["raw_any"]}/{agg["n_plans"]}')


def _baselines(tasks):
    reference = [
        scoring.Plan(t.reference_path(), solver='reference') for t in tasks
    ]
    straight = [
        scoring.Plan(np.stack([t.q_start, t.q_goal]), solver='straight')
        for t in tasks
    ]

    return reference, straight


def _run(model, tasks, maps, occs, grids, label, seed=0):
    torch.manual_seed(seed)
    plans, source, count = _plans(model, tasks, maps, occs, grids, 'cuda')
    reference, straight = _baselines(tasks)
    print(label)
    _report('diffusion', plans, tasks, count)
    _report('reference', reference, tasks)
    _report('straight', straight, tasks)


def _main():
    data = np.load('./cache/diff_data.npz')
    model = diff.TrajectoryDiffusion().to('cuda')
    model.load_state_dict(torch.load('./cache/diff_model.pt'))
    model.eval()

    tasks, maps, occs, grids = _random_set(data)
    _run(model, tasks, maps, occs, grids, 'held-out random layouts')

    tasks, maps, occs, grids = _named_set()
    _run(model, tasks, maps, occs, grids, 'named layouts')


if __name__ == '__main__':
    _main()
