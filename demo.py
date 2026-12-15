import torch
import numpy as np
import diffusion as diff
import eval_diffusion as ev

from PIL import Image
from a_star import astar
from a_star import make_env
from prepare_data import _sdf45
from rrt_star import rrt_star
from env import kinematics
from env import grid as grid_module
from env import task as task_module


LAYOUT = 'random'
SEED = 904
START = (-1.332, -1.440)
GOAL = (0.5, -1.)
SAMPLES = 8
PLANNER = 'diffusion'
MAX_QDOT = 3.14159
DT = 0.05


def _length(path):
    return float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())


def _wrap(q):
    return (np.asarray(q, dtype=float) + np.pi) % (2.0 * np.pi) - np.pi


def _valid(task, path):
    if np.abs(path).max() > 2.0 * np.pi:
        return False

    return task.path_free(path)


def _continuous(path):
    path = np.asarray(path, dtype=float)
    steps = _wrap(np.diff(path, axis=0))
    steps = np.concatenate([np.zeros((1, 2)), np.cumsum(steps, axis=0)])

    return path[0] + steps


def _configs(point, layout):
    grid = task_module.grid_for(layout)
    out = []
    for q in kinematics.ik(np.asarray(point, dtype=float)):
        i, j = grid['to_index'](q)
        if not grid['occ'][i, j]:
            out.append(grid['to_config'](np.asarray((i, j), dtype=float)))

    return out


def _task(layout, start, goal):
    starts = _configs(start, layout)
    if not starts:
        raise ValueError(f'no free configuration for start {start}')

    for q_start in starts:
        p_start = kinematics.fk(q_start)[1]
        for q_goal in _configs(goal, layout):
            p_goal = kinematics.fk(q_goal)[1]
            task = task_module.Task(
                q_start, q_goal, p_start, p_goal, layout, 0
            )
            if task.path_free(task.reference_path()):
                return task

    raise ValueError(f'no free path from {start} to {goal}')


def _densify(path, limit):
    out = [path[0]]
    for a, b in zip(path[:-1], path[1:]):
        count = max(1, int(np.ceil(np.linalg.norm(b - a) / limit)))
        for k in range(1, count + 1):
            out.append(a + (b - a) * k / count)

    return np.array(out)


@torch.no_grad()
def _rollout(model, cond, endpoints, start, goal, every=5):
    x = torch.randn(len(start), diff.T, 2, device=start.device)
    trace = [x[0].cpu().numpy().copy() * diff.PI]

    for step in reversed(range(diff.STEPS)):
        t = torch.full(
            (len(start),), step, device=start.device, dtype=torch.long
        )
        eps = model(x, cond, endpoints, t)
        alpha = diff.ALPHAS[step]
        alpha_bar = diff.ALPHA_BARS[step]
        scale = (1.0 - alpha) / (1.0 - alpha_bar).sqrt()
        mean = (x - scale * eps) / alpha.sqrt()
        if step > 0:
            prev = diff.ALPHA_BARS[step - 1]
            sigma = ((1.0 - prev) / (1.0 - alpha_bar) * (1.0 - alpha)).sqrt()
            x = mean + sigma * torch.randn_like(x)
        else:
            x = mean
        x[:, 0] = start / diff.PI
        x[:, -1] = goal / diff.PI
        if step % every == 0:
            trace.append(x[0].cpu().numpy().copy() * diff.PI)

    return trace


def _figure(frame, occ, title, bounds):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    lo, hi = bounds
    figure = Figure(figsize=(4.0, 4.0), dpi=100)
    canvas = FigureCanvasAgg(figure)
    axes = figure.add_subplot(111)
    axes.imshow(occ, origin='lower',
                extent=(-np.pi, np.pi, -np.pi, np.pi), cmap='Greys',
                alpha=0.4)
    axes.plot(frame[:, 0], frame[:, 1], '-o', linewidth=1.0, markersize=2.0,
              color='#1f77b4')
    axes.plot(frame[0, 0], frame[0, 1], 'o', markersize=6, color='k')
    axes.plot(frame[-1, 0], frame[-1, 1], '*', markersize=12,
              color='#2ca02c')
    axes.set_xlim(lo, hi)
    axes.set_ylim(lo, hi)
    axes.set_title(title, fontsize=8)
    canvas.draw()

    return Image.fromarray(np.asarray(canvas.buffer_rgba())[:, :, :3])


def _diffusion(base, task):
    model = diff.TrajectoryDiffusion().to('cuda')
    model.load_state_dict(torch.load('./cache/diff_model.pt'))
    model.eval()

    grid = task_module.grid_for(base.layout_name)
    maps = _sdf45(grid['occ'])[None]
    torch.manual_seed(int(task.query_id))
    plans, source, _ = ev._plans(
        model, [task], maps, [grid['occ']], [grid], 'cuda', SAMPLES
    )

    start = torch.tensor(task.q_start[None], dtype=torch.float32,
                         device='cuda')
    goal = torch.tensor(grid_module.lift(task.q_start, task.q_goal)[None],
                        dtype=torch.float32, device='cuda')
    sdf45 = torch.tensor(maps, device='cuda')
    cond = diff.condition(sdf45, start, goal)
    endpoints = torch.cat([start / diff.PI, goal / diff.PI], dim=1)
    torch.manual_seed(0)
    trace = _rollout(model, cond, endpoints, start, goal)

    return plans[0].waypoints, 'diffusion', f' ({source[0]})', trace


def _astar(base, task):
    grid = task_module.grid_for(base.layout_name)
    start = tuple(int(v) for v in grid['to_index'](task.q_start))
    goal = tuple(int(v) for v in grid['to_index'](task.q_goal))

    _, angles, _ = astar(grid['occ'], start, goal, MAX_QDOT, DT)
    if angles is None:
        raise RuntimeError(f'astar failed on {base.layout_name}')

    return angles, 'astar', '', None


def _rrt(base, task):
    _, angles, _ = rrt_star(task, MAX_QDOT, DT)
    if angles is None:
        raise RuntimeError(f'rrt_star failed on {base.layout_name}')

    return angles, 'rrt_star', '', None


def _main():
    env, _ = make_env(LAYOUT, SEED, 'rgb_array', None, 6)
    obs, _ = env.reset()

    base = env.unwrapped
    base.max_episode_steps = 5000
    task = _task(base.layout_name, START, GOAL)
    obs, info = env.reset(options={'task': task})

    grid = task_module.grid_for(base.layout_name)
    print(f"Layout {base.layout_name} Start {START} Goal {GOAL}")
    print(f"Snapped start {np.round(task.p_start, 3)} "
          f"goal {np.round(task.p_goal, 3)}")
    print(f"Start cell {grid['to_index'](task.q_start)} "
          f"Goal cell {grid['to_index'](task.q_goal)}")

    if PLANNER == 'astar':
        path, label, note, trace = _astar(base, task)
    elif PLANNER == 'rrt_star':
        path, label, note, trace = _rrt(base, task)
    else:
        path, label, note, trace = _diffusion(base, task)

    print(f"{label} plan{note}, length {_length(path):.3f}")

    if trace:
        last = trace[-1]
        lo = min(-np.pi, float(last.min())) - 0.2
        hi = max(np.pi, float(last.max())) + 0.2
        steps = [
            _figure(frame, grid['occ'], f'step {k * 5}/{diff.STEPS}',
                    (lo, hi))
            for k, frame in enumerate(trace)
        ]
        steps[0].save('diffusion_trace.gif', save_all=True,
                      append_images=steps[1:], duration=80, loop=0)
        print(f"trace saved diffusion_trace.gif frames {len(steps)}")

    path = _continuous(path)
    path = _densify(path, base.max_qdot * base.dt)
    actions = np.diff(path, axis=0) / (base.max_qdot * base.dt)

    frames = []
    done = False
    for action in actions:
        frames.append(Image.fromarray(env.render()))
        obs, reward, terminated, truncated, info = env.step(action)

        done = terminated or truncated
        if done:
            break

    print(f"Reached {info['success']} Steps {len(frames)}")

    frames[0].save(f'{label}.gif', save_all=True, append_images=frames[1:],
                   duration=50, loop=0)


if __name__ == '__main__':
    _main()
