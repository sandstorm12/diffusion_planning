import heapq, numpy as np

from env import env as env_module


ENV_ID = "ArmPlan-v0"
DIRS = [(1,0,1.0), (-1,0,1.0), (0,1,1.0), (0,-1,1.0),
        (1,1,2**.5), (1,-1,2**.5), (-1,1,2**.5), (-1,-1,2**.5)]


def astar(occ, start, goal):
    """occ: bool (n,n) True=collision. start/goal: (i,j). Returns (M,2) index path or None."""
    n = occ.shape[0]
    free = ~occ
    if not free[start] or not free[goal]:
        return None
    def h(i, j):                                   # octile, admissible for sqrt(2) diagonals
        dx, dy = abs(i - goal[0]), abs(j - goal[1])
        return max(dx, dy) + (2**.5 - 1) * min(dx, dy)
    g = {start: 0.0}
    came = {}
    pq = [(h(*start), 0.0, start)]
    while pq:
        _, gu, u = heapq.heappop(pq)
        if u == goal:
            break
        if gu > g.get(u, np.inf):
            continue
        i, j = u
        for di, dj, w in DIRS:
            a, b = i + di, j + dj
            if not (0 <= a < n and 0 <= b < n) or not free[a, b]:
                continue
            if di and dj and not (free[i + di, j] and free[i, j + dj]):
                continue                            # no corner cutting
            ng = gu + w
            if ng < g.get((a, b), np.inf):
                g[(a, b)] = ng
                came[(a, b)] = u
                heapq.heappush(pq, (ng + h(a, b), ng, (a, b)))
    if goal not in g:
        return None
    path = [goal]
    while path[-1] != start:
        path.append(came[path[-1]])
    return np.array(path[::-1])


def make_env(layout: str, seed: int, render_mode, max_steps):
    """Build the environment the way a user does, and say which path was used."""
    kwargs = {"layout": layout, "seed": int(seed), "render_mode": render_mode}
    if env_module.gym is None:
        if max_steps is not None:
            kwargs["max_episode_steps"] = int(max_steps)
        return env_module.ArmPlanEnv(**kwargs), "ArmPlanEnv()"

    # ``gym.make`` consumes ``max_episode_steps`` itself (it would wrap the env
    # in a TimeLimit, and this env already truncates on its own budget), so the
    # override is applied to the environment attribute afterwards.
    env = env_module.gym.make(ENV_ID, **kwargs)
    if max_steps is not None:
        env.unwrapped.max_episode_steps = int(max_steps)
    return env, f"gym.make({ENV_ID!r})"



if __name__ == "__main__":
    env, _ = make_env("elbowflip", 47, "human", None)

    obs, info = env.reset()

    base = env.unwrapped
    cs = base.cspace
    occ = cs.occ

    print(info)

    # astar(occ, )

    # done = False
    # while not done:
    #     env.render()
    #     action = env.action_space.sample()
    #     obs, reward, terminated, truncated, info = env.step(action)

    #     done = terminated or truncated
