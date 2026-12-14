#!/usr/bin/env python3
"""Random-action demo for ``ArmPlan-v0``.

Drives the environment the way a policy does -- ``reset()``, then
``step(action)`` until the episode ends -- with uniformly random actions, and
prints what the policy sees at every logged step: the action, the joint
configuration, the end-effector position and distance-to-goal, the reward and
the termination flags.  The rendered frames become a contact sheet and an
animated GIF.

Run with the project environment::

    /home/hamid/miniconda3/envs/diffplan/bin/python env/demo_random.py
    /home/hamid/miniconda3/envs/diffplan/bin/python env/demo_random.py --layout fold
    /home/hamid/miniconda3/envs/diffplan/bin/python env/demo_random.py --episodes 3 --seed 1
    /home/hamid/miniconda3/envs/diffplan/bin/python env/demo_random.py --hold 10 --no-gif

Artifacts go to ``--outdir`` (default ``figs``): one PNG contact sheet per
episode, plus one GIF per episode when Pillow is installed.  Without gymnasium
the same run uses :class:`env.env.ArmPlanEnv` directly, so the demo works on
the NumPy-only fallback path too.

What to expect
--------------
With ``hold=1`` the arm performs a random walk: one action is uniform in
``[-1, 1]^2``, so a step moves each joint by at most ``max_qdot * dt`` -- 0.157
rad here -- in a random direction.  Episodes therefore usually end in collision
long before the ``max_episode_steps`` budget runs out.  That is the point of the
demo: a random policy is the baseline the planners in :mod:`env.planners` have
to beat, not a planner itself.

Reproducibility
---------------
The constructor ``seed`` seeds the query set, ``env.np_random`` *and* both
spaces, so the same ``--seed`` reproduces the same queries and the same
actions.  The demo calls plain ``reset()`` (no seed), so the episodes of one run
are a continuation of a single stream rather than ``--episodes`` copies of the
same episode.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# ``python env/demo_random.py`` puts ``env/`` on sys.path, not the repo root, so
# the ``env`` package itself would be invisible; add the root in that case.
if __package__ in (None, ""):  # pragma: no cover - only for direct runs
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402  (imports follow the sys.path bootstrap)

from env import kinematics, layouts  # noqa: E402
from env import env as env_module  # noqa: E402
from env.task import GOAL_TOL  # noqa: E402

#: Gymnasium id of the environment, registered by :mod:`env.env`.
ENV_ID = "ArmPlan-v0"


# ------------------------------------------------------------------ helpers
def _pair(values, digits: int = 2) -> str:
    """Format a 2-vector as ``(+0.12, -0.34)``."""
    first, second = (float(v) for v in values)
    return f"({first:+.{digits}f}, {second:+.{digits}f})"


def _obs_line(obs) -> str:
    """Format the 4-element observation and name its fields."""
    values = ", ".join(f"{float(v):+.3f}" for v in obs)
    return f"[{values}]  (q1/pi, q2/pi, gx/2.5, gy/2.5)"


def _tip_distance(env, q) -> float:
    """Distance between the end effector at ``q`` and the goal."""
    _, tip = kinematics.fk(np.asarray(q, dtype=float).reshape(2))
    goal = np.asarray(env.unwrapped.task.p_goal, dtype=float)
    return float(np.linalg.norm(tip - goal))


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


# ---------------------------------------------------------------- rollouts
def run_episode(env, episode: int, hold: int, log_every: int, capture: bool) -> dict:
    """Play one episode with random actions and return its statistics."""
    base = env.unwrapped
    obs, info = env.reset()
    task = base.task
    query = int(info["query_id"])
    frames = [env.render()] if capture else []

    print(
        f"episode {episode}  query {query}  "
        f"reference {info['reference_length']:.3f} rad  "
        f"goal_tol {GOAL_TOL}  budget {base.max_episode_steps}"
    )
    print(
        f"  reset   q={_pair(base.state, 3)}  goal={_pair(task.p_goal)}  "
        f"d={_tip_distance(env, base.state):.3f}"
    )
    print(f"  obs     {_obs_line(obs)}")

    rng = env.action_space
    started = time.perf_counter()
    step_time = 0.0
    total_reward = 0.0
    collisions = 0
    step = 0
    action = None

    while True:
        if action is None or step % hold == 0:
            action = rng.sample()  # uniform in [-1, 1]^2
        tick = time.perf_counter()
        obs, reward, terminated, truncated, info = env.step(action)
        step_time += time.perf_counter() - tick
        step += 1
        total_reward += float(reward)
        collisions += int(info["collision"])
        if capture:
            frames.append(env.render())

        if step % log_every == 0 or terminated or truncated:
            print(
                f"  step {step:3d}  a={_pair(action)}  q={_pair(info['q'], 3)}  "
                f"ee={_pair(info['ee'])}  d={info['distance']:.3f}  "
                f"r={float(reward):+.3f}"
            )
        if terminated or truncated:
            if info["collision"]:
                print("            collision: the arm stopped at the last valid q")
            elif info["success"]:
                print(f"            success: the tip is within {GOAL_TOL} of the goal")
            else:
                print("            truncated: the step budget is exhausted")
            break

    elapsed = time.perf_counter() - started
    if info["success"]:
        result = "success"
    elif info["collision"]:
        result = "collision"
    else:
        result = "truncated"
    print(
        f"  end     {result} at step {step}  return {total_reward:+.3f}  "
        f"final d={info['distance']:.3f}  "
        f"(env.step {1000.0 * step_time / step:.2f} ms, {elapsed:.1f} s wall)"
    )
    return {
        "episode": episode,
        "query": query,
        "steps": step,
        "return": total_reward,
        "result": result,
        "distance": float(info["distance"]),
        "collisions": collisions,
        "ms_step": 1000.0 * step_time / step,
        "seconds": elapsed,
        "frames": frames,
    }


# --------------------------------------------------------------- artifacts
def _contact_sheet(frames, columns: int = 4, rows: int = 2):
    """Up to ``columns * rows`` evenly spaced frames, separated by black rules."""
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


def _save_png(array, path: Path) -> None:
    """Write an ``(H, W, 3)`` uint8 array as a PNG.

    Goes through the Agg canvas directly, so -- like ``ArmPlanEnv.render`` --
    the global matplotlib backend is never touched and the call is head-less.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    height, width = array.shape[:2]
    figure = Figure(figsize=(width / 100.0, height / 100.0), dpi=100)
    canvas = FigureCanvasAgg(figure)
    figure.figimage(
        np.ascontiguousarray(array, dtype=np.uint8), xo=0, yo=0, origin="upper"
    )
    canvas.print_png(str(path))


def _save_gif(frames, path: Path, duration_ms: float, scale: int = 1) -> str:
    """Write the frames as an animated GIF; returns a one-line note."""
    try:
        from PIL import Image
    except ImportError:  # pragma: no cover - depends on the installation
        return "gif skipped (Pillow not installed)"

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
    return f"gif {len(images)} frames, {duration} ms per frame"


# --------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--layout", default="elbowflip", help="layout to roll out on")
    parser.add_argument("--episodes", type=int, default=1, help="number of episodes")
    parser.add_argument("--seed", type=int, default=0, help="query and action seed")
    parser.add_argument(
        "--hold", type=int, default=1, help="steps executed per random action"
    )
    parser.add_argument(
        "--log-every", type=int, default=10, help="print every Nth step"
    )
    parser.add_argument(
        "--max-steps", type=int, default=None, help="override max_episode_steps"
    )
    parser.add_argument("--outdir", default="figs", help="directory for the artifacts")
    parser.add_argument("--no-render", action="store_true", help="no frames at all")
    parser.add_argument("--no-gif", action="store_true", help="skip the animated GIF")
    parser.add_argument(
        "--gif-scale", type=int, default=1, help="downsample factor of the GIF"
    )
    parser.add_argument(
        "--columns", type=int, default=4, help="columns of the contact sheet"
    )
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    if args.layout not in layouts.LAYOUTS:
        parser.error(
            f"unknown layout {args.layout!r}; choose from {sorted(layouts.LAYOUTS)}"
        )
    if args.episodes < 1 or args.hold < 1 or args.log_every < 1:
        parser.error("--episodes, --hold and --log-every must be positive")
    if args.gif_scale < 1 or args.columns < 1:
        parser.error("--gif-scale and --columns must be positive")

    render_mode = None if args.no_render else "rgb_array"
    env, how = make_env(args.layout, args.seed, render_mode, args.max_steps)

    print("=" * 70)
    print("random-action demo")
    print(
        f"layout={args.layout}  episodes={args.episodes}  seed={args.seed}  "
        f"hold={args.hold}  env={how}"
    )
    if env_module.gym is None:
        print("gymnasium: absent (stand-in spaces of env.spaces)")
    else:
        print(f"gymnasium: {env_module.gym.__version__} ({ENV_ID} registered)")
    print("=" * 70)

    outdir = Path(args.outdir)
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

            if stats["frames"]:
                outdir.mkdir(parents=True, exist_ok=True)
                stem = f"demo_random_{args.layout}_seed{args.seed}_ep{episode:02d}"
                sheet = _contact_sheet(stats["frames"], args.columns)
                sheet_path = outdir / f"{stem}.png"
                _save_png(sheet, sheet_path)
                print(
                    f"  saved   {sheet_path}  "
                    f"({sheet.shape[1]}x{sheet.shape[0]} from "
                    f"{len(stats['frames'])} frames)"
                )
                if not args.no_gif:
                    gif_path = outdir / f"{stem}.gif"
                    note = _save_gif(
                        stats["frames"],
                        gif_path,
                        1000.0 * env.unwrapped.dt,
                        args.gif_scale,
                    )
                    print(f"  saved   {gif_path}  ({note})")
            print("-" * 70)
    finally:
        env.close()

    header = (
        f"{'episode':>7} {'query':>6} {'steps':>6} {'return':>8}  "
        f"{'result':<10} {'d_final':>7} {'ms/step':>8}"
    )
    print(header)
    for row in rows:
        print(
            f"{row['episode']:7d} {row['query']:6d} {row['steps']:6d} "
            f"{row['return']:+8.3f}  {row['result']:<10} {row['distance']:7.3f} "
            f"{row['ms_step']:8.2f}"
        )
    successes = sum(1 for row in rows if row["result"] == "success")
    collisions = sum(1 for row in rows if row["result"] == "collision")
    print(
        f"successes {successes}/{len(rows)}  collisions {collisions}  "
        f"truncated {len(rows) - successes - collisions}"
    )
    print(
        "note    a random policy is the baseline: it walks without looking at "
        "the obstacles,\n        so a collision is a likely outcome, not a "
        "failure of the environment."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

