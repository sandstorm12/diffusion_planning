import lmdb
import heapq
import pickle
import numpy as np

from PIL import Image
from tqdm import tqdm
from env import layouts
from env import task as task_module
from env import env as env_module
from env.dataset import make_queries


ENV_ID = 'ArmPlan-v0'
DIRS = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
        (1, 1, 2**.5), (1, -1, 2**.5), (-1, 1, 2**.5), (-1, -1, 2**.5)]


def _octile(node, goal):
    dx = abs(node[0] - goal[0])
    dy = abs(node[1] - goal[1])

    return max(dx, dy) + (2**.5 - 1) * min(dx, dy)


def _neighbours(node, n, free):
    i, j = node
    for di, dj, cost in DIRS:
        a, b = i + di, j + dj
        if not (0 <= a < n and 0 <= b < n) or not free[a, b]:
            continue
        if di and dj and not (free[i + di, j] and free[i, j + dj]):
            continue
        yield (a, b), cost


def _reconstruct(came, start, goal):
    path = [goal]
    while path[-1] != start:
        path.append(came[path[-1]])

    return np.array(path[::-1])


def _angles(index, n):
    delta = 2.0 * np.pi / n

    return -np.pi + (np.asarray(index, dtype=float) + 0.5) * delta


def astar(occ, start, goal, max_qdot, dt):
    n = occ.shape[0]
    free = ~occ
    if not free[start] or not free[goal]:
        return None, None, None

    g = {start: 0.0}
    came = {}
    pq = [(_octile(start, goal), 0.0, start)]
    while pq:
        _, gu, node = heapq.heappop(pq)
        if node == goal:
            path = _reconstruct(came, start, goal)
            angles = _angles(path, n)
            return path, angles, np.diff(angles, axis=0) / (max_qdot * dt)
        if gu > g.get(node, np.inf):
            continue

        for nxt, cost in _neighbours(node, n, free):
            ng = gu + cost
            if ng < g.get(nxt, np.inf):
                g[nxt] = ng
                came[nxt] = node
                heapq.heappush(pq, (ng + _octile(nxt, goal), ng, nxt))

    return None, None, None


def make_env(layout, seed, render_mode, max_steps, n_obstacles=4):
    kwargs = {'layout': layout, 'seed': int(seed), 'render_mode': render_mode}
    if layout == 'random':
        kwargs['n_obstacles'] = int(n_obstacles)

    if env_module.gym is None:
        if max_steps is not None:
            kwargs['max_episode_steps'] = int(max_steps)
        return env_module.ArmPlanEnv(**kwargs), 'ArmPlanEnv()'

    env = env_module.gym.make(ENV_ID, **kwargs)
    if max_steps is not None:
        env.unwrapped.max_episode_steps = int(max_steps)

    return env, f'gym.make({ENV_ID!r})'


MAX_QDOT = 3.14159
DT = 0.05
NUM_SAMPLES = 1000


def _main():
    dataset_path = './dataset/astar.lmdb'
    dataset = lmdb.open(dataset_path, map_size=int(1e10))

    for idx in tqdm(range(NUM_SAMPLES)):
        name = layouts.random_layout(idx, 6)
        task = make_queries(name, 'test', idx, count=1)[0]

        grid = task_module.grid_for(name)
        occ = grid['occ']

        start = tuple(int(v) for v in grid['to_index'](task.q_start))
        goal = tuple(int(v) for v in grid['to_index'](task.q_goal))

        path, angles, actions = astar(occ, start, goal, MAX_QDOT, DT)

        with dataset.begin(write=True) as db:
            sample = (start, goal, occ, path, angles, actions)
            db.put(f"{idx:05d}".encode(), pickle.dumps(sample))

    dataset.sync()


if __name__ == '__main__':
    _main()
