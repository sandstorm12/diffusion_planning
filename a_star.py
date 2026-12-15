import heapq
import numpy as np

from PIL import Image
from env import layouts
from env import env as env_module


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


def _main():
    # layouts.LAYOUTS['custom'] = [
    #     [(0.5, 0.5), (0.8, 0.5), (0.8, 0.8), (0.5, 0.8)],
    #     [(-0.5, -0.5), (-0.8, -0.5), (-0.8, -0.8), (-0.5, -0.8)],
    # ]
    env, _ = make_env('random', 48, 'rgb_array', None, 6)

    obs, info = env.reset()

    base = env.unwrapped
    cs = base.cspace
    occ = cs.occ

    start = info['start_cell']
    goal = info['goal_cell']

    print(f"Start {np.round(info['start'], 3)} "
          f"Goal {np.round(info['goal'], 3)}")
    print(f"Cells {start} {goal}")

    path, angles, actions = astar(occ, start, goal, base.max_qdot, base.dt)
    # print(path)
    # print(angles)
    # print(actions)

    frames = []
    done = False
    for action in actions:
        frames.append(Image.fromarray(env.render()))
        obs, reward, terminated, truncated, info = env.step(action)

        done = terminated or truncated
        if done:
            break

    frames[0].save('a_star.gif', save_all=True, append_images=frames[1:],
                   duration=50, loop=0)


if __name__ == '__main__':
    _main()
