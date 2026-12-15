import numpy as np

from PIL import Image
from env import layouts
from env import env as env_module
from env import grid as grid_module
from env.reference import polyline_length


ENV_ID = 'ArmPlan-v0'
STEP = 0.1
RADIUS = 0.15
GOAL_BIAS = 0.1
MAX_ITER = 5000
SEED = 0


def _nearest(nodes, q):
    distances = np.linalg.norm(grid_module.wrap(nodes - q), axis=1)

    return int(np.argmin(distances))


def _near(nodes, q, radius):
    distances = np.linalg.norm(grid_module.wrap(nodes - q), axis=1)

    return np.flatnonzero(distances <= radius)


def _best_parent(task, nodes, near, q_new, costs):
    best = -1
    best_cost = np.inf
    for index in near:
        cost = costs[index] + task.distance(nodes[index], q_new)
        if cost >= best_cost:
            continue
        if not task.is_motion_valid(nodes[index], q_new):
            continue
        best = int(index)
        best_cost = cost

    return best, best_cost


def _rewire(task, nodes, near, index, costs, parents):
    for other in near:
        cost = costs[index] + task.distance(nodes[index], nodes[other])
        if cost >= costs[other]:
            continue
        if not task.is_motion_valid(nodes[index], nodes[other]):
            continue
        parents[other] = index
        costs[other] = cost


def _extend(task, nodes, parents, costs, q_rand, radius):
    node = _nearest(nodes, q_rand)
    q_new = task.steer(nodes[node], q_rand, STEP)
    if not task.is_motion_valid(nodes[node], q_new):
        return nodes, -1

    near = _near(nodes, q_new, radius)
    parent, cost = _best_parent(task, nodes, near, q_new, costs)
    if parent < 0:
        return nodes, -1

    nodes = np.vstack([nodes, q_new])
    parents.append(parent)
    costs.append(cost)
    index = len(parents) - 1
    _rewire(task, nodes, near, index, costs, parents)

    return nodes, index


def _path(nodes, parents, index, q_goal):
    path = [q_goal]
    while index != -1:
        path.append(nodes[index])
        index = parents[index]

    return np.array(path[::-1])


def _shortest(nodes, parents, goals, q_goal):
    paths = [_path(nodes, parents, index, q_goal) for index in goals]

    return min(paths, key=polyline_length)


def rrt_star(task, max_qdot, dt):
    rng = np.random.default_rng(SEED)
    q_goal = np.asarray(task.q_goal, dtype=float)
    radius = min(RADIUS, max_qdot * dt)

    nodes = np.asarray(task.q_start, dtype=float)[None]
    parents = [-1]
    costs = [0.0]
    goals = []

    for _ in range(MAX_ITER):
        if rng.random() < GOAL_BIAS:
            q_rand = q_goal
        else:
            q_rand = task.sample_batch(1, rng)

        nodes, index = _extend(task, nodes, parents, costs, q_rand, radius)
        if index < 0:
            continue
        if task.distance(nodes[index], q_goal) > STEP:
            continue
        if not task.is_motion_valid(nodes[index], q_goal):
            continue
        goals.append(index)

    if not goals:
        return None, None, None

    angles = _shortest(nodes, parents, goals, q_goal)
    angles = np.unwrap(angles, axis=0, period=2.0 * np.pi)
    return task.cspace.to_index(angles), angles, np.diff(angles, axis=0) / (max_qdot * dt)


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


def _main():
    layouts.LAYOUTS['custom'] = [
        [(0.5, 0.5), (0.8, 0.5), (0.8, 0.8), (0.5, 0.8)],
        [(-0.5, -0.5), (-0.8, -0.5), (-0.8, -0.8), (-0.5, -0.8)],
    ]
    env, _ = make_env('custom', 132, 'rgb_array', None)

    obs, info = env.reset()

    base = env.unwrapped
    task = info['task']

    print(f"Start {info['start']} Goal {info['goal']}")

    path, angles, actions = rrt_star(task, base.max_qdot, base.dt)
    print(path)
    print(angles)
    print(actions)

    frames = []
    done = False
    for action in actions:
        frames.append(Image.fromarray(env.render()))
        obs, reward, terminated, truncated, info = env.step(action)

        done = terminated or truncated
        if done:
            break

    frames[0].save('rrt_star.gif', save_all=True, append_images=frames[1:],
                   duration=50, loop=0)


if __name__ == '__main__':
    _main()
