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

    return np.stack([np.interp(td, t, path[:, 0]), np.interp(td, t, path[:, 1])], axis=1)


def _repair(path, phi, margin=MARGIN, iters=ITERS):
    gy, gx = np.gradient(phi)
    out = path.copy()

    for _ in range(iters):
        coords = (out + np.pi) / DELTA - 0.5
        value = map_coordinates(phi, [coords[:, 0], coords[:, 1]], order=1, mode='nearest')
        push = np.clip(margin - value, 0.0, None)
        if push.max() <= 1e-4:
            break
        grad = np.stack(
            [
                map_coordinates(gy, [coords[:, 0], coords[:, 1]], order=1, mode='nearest'),
                map_coordinates(gx, [coords[:, 0], coords[:, 1]], order=1, mode='nearest'),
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
            grid,
            tuple(int(v) for v in grid['to_index'](a)),
            tuple(int(v) for v in grid['to_index'](b)),
        )
        if not cells:
            return None
        body = grid['to_config'](np.asarray(cells, dtype=float))
        out.extend(body[1:])
        out.append(b)

    return np.array(out)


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
    start = torch.tensor(np.stack([t.q_start for t in tasks]), dtype=torch.float32, device=device)
    goal = torch.tensor(np.stack([t.q_goal for t in tasks]), dtype=torch.float32, device=device)
    sdf45 = torch.tensor(maps, dtype=torch.float32, device=device)
    cond = diff.condition(sdf45, start, goal)
    endpoints = torch.cat([start / diff.PI, goal / diff.PI], dim=1)

    n = len(tasks)
    chosen = [None] * n
    source = ['reference'] * n
    best = [np.inf] * n
    last = [None] * n
    raw_any = [False] * n
    phis = [_signed(occ) for occ in occs]
    count = {'raw': 0, 'repair': 0, 'splice': 0, 'reference': 0}

    for _ in range(samples):
        angles = diff.sample(model, cond, endpoints, start, goal).cpu().numpy()

        for k, path in enumerate(angles):
            last[k] = path
            if tasks[k].path_free(path):
                raw_any[k] = True
                if _length(path) < best[k]:
                    chosen[k] = path
                    source[k] = 'raw'
                    best[k] = _length(path)
                continue

            fixed = _repair(_dense(path), phis[k])
            if tasks[k].path_free(fixed) and _length(fixed) < best[k]:
                chosen[k] = fixed
                source[k] = 'repair'
                best[k] = _length(fixed)

    for k in range(n):
        if chosen[k] is not None:
            continue
        fixed = _splice(_snap(last[k], occs[k], grids[k]), tasks[k], grids[k])
        if fixed is not None and tasks[k].path_free(fixed):
            chosen[k] = fixed
            source[k] = 'splice'
        else:
            chosen[k] = tasks[k].reference_path()

    for label in source:
        count[label] += 1
    count['raw_any'] = int(np.sum(raw_any))

    return [scoring.Plan(path, solver='diffusion') for path in chosen], source, count


def _report(label, plans, tasks, count):
    result = scoring.score_plans(plans, tasks)
    agg = result['aggregate']
    ratio = result['optimality_ratio']
    print(
        f'{label:<10} validity {agg["validity"]:.3f}  success {agg["success"]:.3f}  '
        f'ratio {agg["optimality_ratio"]:.3f} (max {ratio.max():.3f})  '
        f'endpoint {agg["endpoint_error"]:.2e}  n {agg["n_plans"]}'
    )
    if count:
        print(f'{"":<10} sources raw {count.get("raw", 0)}  repair {count.get("repair", 0)}  '
              f'splice {count.get("splice", 0)}  reference {count.get("reference", 0)}  '
              f'raw-pass {count.get("raw_any", 0)}/{agg["n_plans"]}')


def _baselines(tasks):
    reference = [scoring.Plan(t.reference_path(), solver='reference') for t in tasks]
    straight = [scoring.Plan(np.stack([t.q_start, t.q_goal]), solver='straight') for t in tasks]

    return reference, straight


def _main():
    torch.manual_seed(0)
    model = diff.TrajectoryDiffusion().to('cuda')
    model.load_state_dict(torch.load('./cache/diff_model.pt'))
    model.eval()

    data = np.load('./cache/diff_data.npz')

    tasks, maps, occs, grids = _random_set(data)
    plans, source, count = _plans(model, tasks, maps, occs, grids, 'cuda')
    reference, straight = _baselines(tasks)
    print('held-out random layouts')
    _report('diffusion', plans, tasks, count)
    _report('reference', reference, tasks, {})
    _report('straight', straight, tasks, {})

    tasks, maps, occs, grids = _named_set()
    plans, source, count = _plans(model, tasks, maps, occs, grids, 'cuda')
    reference, straight = _baselines(tasks)
    print('named layouts')
    _report('diffusion', plans, tasks, count)
    _report('reference', reference, tasks, {})
    _report('straight', straight, tasks, {})


if __name__ == '__main__':
    _main()
