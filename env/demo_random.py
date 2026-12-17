import sys
import time
import argparse

from pathlib import Path

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from env.task import GOAL_TOL
from env import env as env_module
from env import kinematics, layouts

ENV_ID = 'ArmPlan-v0'


def _pair(values, digits=2):
    first, second = (float(v) for v in values)
    return f'({first:+.{digits}f}, {second:+.{digits}f})'


def _obs_line(obs):
    values = ', '.join(f'{float(v):+.3f}' for v in obs)
    return f'[{values}]  (q1/pi, q2/pi, gx/2.5, gy/2.5)'


def _tip_distance(env, q):
    _, tip = kinematics.fk(np.asarray(q, dtype=float).reshape(2))
    goal = np.asarray(env.unwrapped.task.p_goal, dtype=float)

    return float(np.linalg.norm(tip - goal))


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


def _log_step(step, action, reward, info, log_every, terminated, truncated):
    if step % log_every == 0 or terminated or truncated:
        print(
            f"  step {step:3d}  a={_pair(action)}  q={_pair(info['q'], 3)}  "
            f"ee={_pair(info['ee'])}  d={info['distance']:.3f}  "
            f'r={float(reward):+.3f}'
        )


def _log_end(info):
    if info['collision']:
        print('            collision: the arm stopped at the last valid q')
    elif info['success']:
        print(f'            success: the tip is within {GOAL_TOL} of the goal')
    else:
        print('            truncated: the step budget is exhausted')


def _open_episode(env, episode, capture):
    obs, info = env.reset()
    base = env.unwrapped
    task = base.task

    print(
        f'episode {episode}  query {int(info["query_id"])}  '
        f"reference {info['reference_length']:.3f} rad  "
        f'goal_tol {GOAL_TOL}  budget {base.max_episode_steps}'
    )
    print(
        f'  reset   q={_pair(base.state, 3)}  goal={_pair(task.p_goal)}  '
        f'd={_tip_distance(env, base.state):.3f}'
    )
    print(f'  obs     {_obs_line(obs)}')

    return [env.render()] if capture else []


def _roll(env, hold, log_every, capture, frames):
    rng = env.action_space
    step_time = 0.0
    total_reward = 0.0
    collisions = 0
    step = 0
    action = None

    while True:
        if action is None or step % hold == 0:
            action = rng.sample()

        tick = time.perf_counter()
        obs, reward, terminated, truncated, info = env.step(action)
        step_time += time.perf_counter() - tick
        step += 1
        total_reward += float(reward)
        collisions += int(info['collision'])
        if capture:
            frames.append(env.render())

        _log_step(step, action, reward, info, log_every, terminated, truncated)
        if terminated or truncated:
            _log_end(info)
            break

    return step, total_reward, collisions, step_time, info


def run_episode(env, episode, hold, log_every, capture):
    frames = _open_episode(env, episode, capture)
    started = time.perf_counter()
    step, total_reward, collisions, step_time, info = _roll(
        env, hold, log_every, capture, frames
    )
    elapsed = time.perf_counter() - started

    if info['success']:
        result = 'success'
    elif info['collision']:
        result = 'collision'
    else:
        result = 'truncated'
    print(
        f'  end     {result} at step {step}  return {total_reward:+.3f}  '
        f"final d={info['distance']:.3f}  "
        f'(env.step {1000.0 * step_time / step:.2f} ms, {elapsed:.1f} s wall)'
    )

    return {
        'episode': episode,
        'query': int(env.unwrapped.task.query_id),
        'steps': step,
        'return': total_reward,
        'result': result,
        'distance': float(info['distance']),
        'collisions': collisions,
        'ms_step': 1000.0 * step_time / step,
        'seconds': elapsed,
        'frames': frames,
    }


def _contact_sheet(frames, columns=4, rows=2):
    if not frames:
        return None

    count = min(len(frames), columns * rows)
    if count > 1:
        picks = np.linspace(0, len(frames) - 1, count).round().astype(int)
        tiles = [frames[int(i)] for i in picks]
    else:
        tiles = [frames[0]]

    tiles = [np.pad(f, ((1, 1), (1, 1), (0, 0)), constant_values=0) for f in tiles]
    blank = np.zeros_like(tiles[0])
    while len(tiles) % columns:
        tiles.append(blank)

    strips = [
        np.concatenate(tiles[i : i + columns], axis=1)
        for i in range(0, len(tiles), columns)
    ]
    return np.concatenate(strips, axis=0)


def _save_png(array, path):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    height, width = array.shape[:2]
    figure = Figure(figsize=(width / 100.0, height / 100.0), dpi=100)
    canvas = FigureCanvasAgg(figure)
    figure.figimage(
        np.ascontiguousarray(array, dtype=np.uint8), xo=0, yo=0, origin='upper'
    )
    canvas.print_png(str(path))


def _save_gif(frames, path, duration_ms, scale=1):
    try:
        from PIL import Image
    except ImportError:
        return 'gif skipped (Pillow not installed)'

    images = []
    for frame in frames:
        image = Image.fromarray(np.ascontiguousarray(frame, dtype=np.uint8))
        if scale > 1:
            size = (max(1, image.width // scale), max(1, image.height // scale))
            image = image.resize(size, Image.Resampling.BOX)
        images.append(image)

    duration = max(1, int(round(duration_ms)))
    images[0].save(
        str(path),
        save_all=True,
        append_images=images[1:],
        duration=duration,
        loop=0,
        optimize=True,
    )
    return f'gif {len(images)} frames, {duration} ms per frame'


def _save_artifacts(stats, args, env, outdir):
    outdir.mkdir(parents=True, exist_ok=True)
    stem = f"demo_random_{args.layout}_seed{args.seed}_ep{stats['episode']:02d}"

    sheet = _contact_sheet(stats['frames'], args.columns)
    sheet_path = outdir / f'{stem}.png'
    _save_png(sheet, sheet_path)
    print(
        f'  saved   {sheet_path}  '
        f"({sheet.shape[1]}x{sheet.shape[0]} from {len(stats['frames'])} frames)"
    )

    if not args.no_gif:
        gif_path = outdir / f'{stem}.gif'
        note = _save_gif(stats['frames'], gif_path, 1000.0 * env.unwrapped.dt, args.gif_scale)
        print(f'  saved   {gif_path}  ({note})')


def _summary(rows):
    print(
        f"{'episode':>7} {'query':>6} {'steps':>6} {'return':>8}  "
        f"{'result':<10} {'d_final':>7} {'ms/step':>8}"
    )
    for row in rows:
        print(
            f"{row['episode']:7d} {row['query']:6d} {row['steps']:6d} "
            f"{row['return']:+8.3f}  {row['result']:<10} {row['distance']:7.3f} "
            f"{row['ms_step']:8.2f}"
        )

    successes = sum(1 for row in rows if row['result'] == 'success')
    collisions = sum(1 for row in rows if row['result'] == 'collision')
    print(
        f'successes {successes}/{len(rows)}  collisions {collisions}  '
        f'truncated {len(rows) - successes - collisions}'
    )
    print(
        'note    a random policy is the baseline: it walks without looking at '
        'the obstacles,\n        so a collision is a likely outcome, not a '
        'failure of the environment.'
    )


def _parse_args():
    parser = argparse.ArgumentParser(description='random-action demo for ArmPlan-v0')
    parser.add_argument('--layout', default='elbowflip', help='layout to roll out on')
    parser.add_argument('--episodes', type=int, default=1, help='number of episodes')
    parser.add_argument('--seed', type=int, default=0, help='query and action seed')
    parser.add_argument('--hold', type=int, default=1, help='steps executed per random action')
    parser.add_argument('--log-every', type=int, default=10, help='print every Nth step')
    parser.add_argument('--max-steps', type=int, default=None, help='override max_episode_steps')
    parser.add_argument('--outdir', default='figs', help='directory for the artifacts')
    parser.add_argument('--no-render', action='store_true', help='no frames at all')
    parser.add_argument('--no-gif', action='store_true', help='skip the animated GIF')
    parser.add_argument('--gif-scale', type=int, default=1, help='downsample factor of the GIF')
    parser.add_argument('--columns', type=int, default=4, help='columns of the contact sheet')
    args = parser.parse_args()

    if args.layout not in layouts.LAYOUTS:
        parser.error(f'unknown layout {args.layout!r}; choose from {sorted(layouts.LAYOUTS)}')
    if args.episodes < 1 or args.hold < 1 or args.log_every < 1:
        parser.error('--episodes, --hold and --log-every must be positive')
    if args.gif_scale < 1 or args.columns < 1:
        parser.error('--gif-scale and --columns must be positive')

    return args


def _run_episodes(env, args, outdir):
    rows = []
    try:
        for episode in range(1, args.episodes + 1):
            stats = run_episode(
                env,
                episode=episode,
                hold=args.hold,
                log_every=args.log_every,
                capture=not args.no_render,
            )
            rows.append(stats)

            if stats['frames']:
                _save_artifacts(stats, args, env, outdir)
            print('-' * 70)
    finally:
        env.close()

    return rows


def _main():
    args = _parse_args()

    render_mode = None if args.no_render else 'rgb_array'
    env, how = make_env(args.layout, args.seed, render_mode, args.max_steps)

    print('=' * 70)
    print('random-action demo')
    print(
        f'layout={args.layout}  episodes={args.episodes}  seed={args.seed}  '
        f'hold={args.hold}  env={how}'
    )
    if env_module.gym is None:
        print('gymnasium: absent (stand-in spaces of env.spaces)')
    else:
        print(f'gymnasium: {env_module.gym.__version__} ({ENV_ID} registered)')
    print('=' * 70)

    rows = _run_episodes(env, args, Path(args.outdir))
    _summary(rows)

    return 0


if __name__ == '__main__':
    sys.exit(_main())
