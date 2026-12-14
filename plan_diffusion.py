import torch
import numpy as np
import diffusion as diff
import eval_diffusion as ev
from PIL import Image
from a_star import make_env
from prepare_data import _sdf45
from env import task as task_module


SAMPLES = 8


def _densify(path, limit):
    out = [path[0]]
    for a, b in zip(path[:-1], path[1:]):
        count = int(np.ceil(np.linalg.norm(b - a) / limit))
        for k in range(1, count + 1):
            out.append(a + (b - a) * k / count)

    return np.array(out)


def _main():
    env, _ = make_env('random', 141, 'rgb_array', None, 6)
    obs, info = env.reset()

    base = env.unwrapped
    task = base.task
    grid = task_module.grid_for(base.layout_name)

    print(f"Start {info['start']} Goal {info['goal']}")

    model = diff.TrajectoryDiffusion().to('cuda')
    model.load_state_dict(torch.load('./cache/diff_model.pt'))
    model.eval()

    maps = _sdf45(base.cspace.occ)[None]
    plans, source, _ = ev._plans(
        model, [task], maps, [base.cspace.occ], [grid], 'cuda', SAMPLES
    )
    waypoints = plans[0].waypoints
    path = _densify(waypoints, base.max_qdot * base.dt)
    actions = np.diff(path, axis=0) / (base.max_qdot * base.dt)

    print(
        f'Source {source[0]} Valid {task.path_free(waypoints)} '
        f'Steps {len(actions)}'
    )
    print(f'Max action {np.abs(actions).max():.3f}')

    frames = []
    done = False
    for action in actions:
        frames.append(Image.fromarray(env.render()))
        obs, reward, terminated, truncated, info = env.step(action)

        done = terminated or truncated
        if done:
            break

    print(f"Reached {info['success']} Frames {len(frames)}")

    frames[0].save('diffusion.gif', save_all=True, append_images=frames[1:],
                   duration=50, loop=0)


if __name__ == '__main__':
    _main()
