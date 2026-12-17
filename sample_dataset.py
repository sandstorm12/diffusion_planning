import lmdb
import pickle
import numpy as np

from tqdm import tqdm
from env import layouts
from env import grid as grid_module
from env import task as task_module
from env import env as env_module
from env.dataset import make_queries


ENV_ID = 'ArmPlan-v0'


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

        cells = grid_module.astar(grid, start, goal)
        if not cells:
            continue

        body = grid['to_config'](np.asarray(cells, dtype=float))
        angles = np.vstack([task.q_start[None], body, task.q_goal[None]])
        angles = np.unwrap(angles, axis=0, period=2.0 * np.pi)
        actions = np.diff(angles, axis=0) / (MAX_QDOT * DT)

        sample = (start, goal, occ, np.asarray(cells), angles, actions)
        with dataset.begin(write=True) as db:
            db.put(f'{idx:05d}'.encode(), pickle.dumps(sample))

    dataset.sync()


if __name__ == '__main__':
    _main()
