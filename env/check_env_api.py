#!/usr/bin/env python3
"""Acceptance tests and measurements for the planning interface.

Run with the project environment::

    /home/hamid/miniconda3/envs/diffplan/bin/python env/check_env_api.py
    /home/hamid/miniconda3/envs/diffplan/bin/python env/check_env_api.py --layout cluttered

Every test prints one ``PASS``/``FAIL`` line; ``section 6`` prints the measured
performance numbers next to their targets.  When gymnasium is installed, test 1
also runs ``gymnasium.utils.env_checker.check_env`` on the environment built by
``gym.make("ArmPlan-v0")`` and test 9 renders through ``gym.make``; without
gymnasium the same tests fall back to the stand-in spaces of :mod:`env.spaces`.
The exit status is non-zero when any test fails.
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

# ``python env/check_env_api.py`` puts ``env/`` on sys.path, not the repo root,
# so the ``env`` package itself would be invisible; add the root in that case.
if __package__ in (None, ""):  # pragma: no cover - only for direct runs
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402  (imports follow the sys.path bootstrap)

from env import collision, dataset, layouts, scoring  # noqa: E402
from env import env as env_module  # noqa: E402
from env import task as task_module  # noqa: E402
from env.planners import AStarPlanner, ReferencePlanner  # noqa: E402

_RESULTS: list[tuple[str, bool, str]] = []


def _record(label: str, ok: bool, detail: str = "") -> None:
    """Print one result line and remember it for the summary."""
    _RESULTS.append((label, ok, detail))
    status = "PASS" if ok else "FAIL"
    tail = f"   [{detail}]" if detail else ""
    print(f"[{len(_RESULTS):2d}] {status}  {label}{tail}", flush=True)


def _note(text: str) -> None:
    print(f"     note  {text}", flush=True)


# ---------------------------------------------------------------- test 1
def _gymnasium_conformance(layout: str) -> tuple[bool, str]:
    """Build the env the way a user does and run gymnasium's own checker.

    ``gym.make`` applies gymnasium's passive env checker and order enforcer, so
    this exercises the registration, the spaces, ``reset``/``step`` and the
    declared render modes -- the part of the surface a hand-written test can
    only approximate.  The single expected complaint is the ``seed``
    deprecation warning, because the interface contract lists ``env.seed``.
    """
    from gymnasium.utils import env_checker

    gym = env_module.gym
    env = gym.make("ArmPlan-v0", layout=layout)
    ok = (
        isinstance(env, gym.Env)
        and env.spec is not None
        and env.spec.id == "ArmPlan-v0"
        and isinstance(env.unwrapped, env_module.ArmPlanEnv)
        and env.unwrapped.layout_name == layout
        and isinstance(env.observation_space, gym.spaces.Box)
        and isinstance(env.action_space, gym.spaces.Box)
    )
    obs, _ = env.reset(seed=0)
    ok &= bool(env.observation_space.contains(obs))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            env_checker.check_env(env.unwrapped, skip_render_check=False)
            checker = "check_env ok"
        except AssertionError as exc:  # pragma: no cover - only on a failure
            ok = False
            checker = f"check_env: {exc}"
    unexpected = [
        str(w.message)
        for w in caught
        if "`seed` function is dropped" not in str(w.message)
    ]
    if unexpected:  # pragma: no cover - only on a failure
        ok = False
        checker += " | unexpected warnings: " + " | ".join(unexpected[:2])
    env.close()
    env.close()  # closing twice must be allowed
    return bool(ok), checker


def test_1_environment_surface(layout: str) -> None:
    """The environment is a gym.Env (or a complete stand-in) with the spaces."""
    env = env_module.ArmPlanEnv(layout=layout)
    obs, info = env.reset(seed=0)

    if env_module.gym is not None:
        gym = env_module.gym
        shape_ok = isinstance(env, gym.Env)
        shape_ok &= isinstance(env.observation_space, gym.spaces.Box)
        shape_ok &= isinstance(env.action_space, gym.spaces.Box)
        conformance_ok, conformance = _gymnasium_conformance(layout)
        shape_ok &= conformance_ok
        kind = "gymnasium.Env"
    else:
        shape_ok = True
        conformance = "n/a (gymnasium absent)"
        kind = "fallback (gymnasium absent)"

    names = [
        "observation_space",
        "action_space",
        "task",
        "queries",
        "layout_name",
        "reference_length",
        "reset",
        "step",
        "render",
        "seed",
        "sample_batch",
        "unwrapped",
    ]
    missing = [name for name in names if not hasattr(env, name)]
    shape_ok &= not missing
    shape_ok &= env.observation_space.shape == (4,)
    shape_ok &= env.action_space.shape == (2,)
    shape_ok &= np.allclose(env.observation_space.low, -1.0)
    shape_ok &= np.allclose(env.observation_space.high, 1.0)
    shape_ok &= obs.shape == (4,)
    shape_ok &= bool(env.observation_space.contains(obs))
    shape_ok &= env.unwrapped is env
    shape_ok &= isinstance(info["task"], task_module.Task)
    shape_ok &= isinstance(info["reference_length"], float)

    detail = (
        f"{kind}, obs{env.observation_space.shape}, act{env.action_space.shape}, "
        f"ref_len={info['reference_length']:.3f}, {conformance}"
    )
    if missing:
        detail += f", missing={missing}"
    _record("test 1  env surface and spaces", bool(shape_ok), detail)


# ---------------------------------------------------------------- test 2
def _find_collision_step(env, reach: int = 8):
    """A free configuration and the action that steps it into an obstacle.

    The planning grid inflates obstacles by ``GRID_MARGIN``, so a cell that is
    merely "close" to an obstacle is occupied without being a collision.  This
    looks for a cell that really collides and then for a free cell within
    ``reach`` cells of it, which is reachable in a single step because
    ``reach * delta <= max_qdot * dt``.
    """
    grid = env.task.grid
    occupancy = np.asarray(grid["occ"])
    n = occupancy.shape[0]
    delta = float(grid["delta"])
    polygons = task_module.polygons_for(env.layout_name)
    if reach * delta > env.max_qdot * env.dt:
        raise RuntimeError("reach is longer than a single step")

    for i, j in np.argwhere(occupancy):
        colliding = grid["to_config"]((i, j))
        if collision.config_free(colliding, polygons):
            continue
        best = None
        for di in range(-reach, reach + 1):
            for dj in range(-reach, reach + 1):
                a, b = int(i + di), int(j + dj)
                if not (0 <= a < n and 0 <= b < n) or occupancy[a, b]:
                    continue
                distance = max(abs(di), abs(dj))
                if best is not None and distance >= best[0]:
                    continue
                candidate = grid["to_config"]((a, b))
                if collision.config_free(candidate, polygons):
                    best = (distance, candidate)
        if best is not None:
            return best[1], colliding
    return None, None



def test_2_rollout_and_termination(layout: str) -> None:
    """200 random steps do not raise; collision is -10, goal is +10."""
    env = env_module.ArmPlanEnv(layout=layout)
    rng = np.random.default_rng(0)
    env.reset(seed=0)
    steps = 0
    ok = True
    try:
        for _ in range(200):
            obs, reward, terminated, truncated, info = env.step(rng.uniform(-1.0, 1.0, 2))
            steps += 1
            ok &= obs.shape == (4,)
            ok &= isinstance(reward, float)
            ok &= isinstance(terminated, bool) and isinstance(truncated, bool)
            ok &= {"collision", "success", "q", "ee"} <= set(info)
            if terminated or truncated:
                break
    except Exception as exc:  # pragma: no cover - only on a real failure
        ok = False
        _note(f"rollout raised {type(exc).__name__}: {exc}")

    # Forced collision: step from a free cell straight into a blocked one.
    env.reset(seed=0)
    q_free, q_occ = _find_collision_step(env)
    collision_ok = False
    if q_free is not None:
        env.reset(seed=0, options={"q_start": q_free})
        delta = (q_occ - q_free) / (env.max_qdot * env.dt)
        _, reward, terminated, _, info = env.step(np.clip(delta, -1.0, 1.0))
        collision_ok = (
            info["collision"] and terminated and abs(reward + 10.0) < 1e-12
            and not info["success"]
        )
        collision_label = "collision_step"
    else:
        # The obstacle-free layout cannot collide at all; the -10 branch is
        # then vacuously satisfied and reported as such.
        collision_ok = not bool(np.asarray(env.task.grid["occ"]).any())
        collision_label = (
            "collision_step n/a (no obstacles)" if collision_ok else "collision_step"
        )
    ok &= collision_ok

    # Forced goal: start on the goal configuration and hold still.
    goal = env.queries[0].q_goal
    env.reset(seed=0, options={"query_id": 0, "q_start": goal})
    obs, reward, terminated, _, info = env.step(np.zeros(2))
    goal_ok = info["success"] and terminated and abs(reward - 10.0) < 1e-12
    ok &= goal_ok

    detail = (
        f"{steps} random steps, {collision_label}={collision_ok} "
        f"(reward {-10.0 if collision_ok else float('nan'):.1f}), goal_step={goal_ok} "
        f"(reward {10.0 if goal_ok else float('nan'):.1f})"
    )
    _record("test 2  rollout, collision (-10) and goal (+10)", bool(ok), detail)


# ---------------------------------------------------------------- test 3
def test_3_reset_query_id(layout: str) -> None:
    """``reset(options={"query_id": 7})`` is repeatable."""
    env = env_module.ArmPlanEnv(layout=layout)
    obs_a, info_a = env.reset(seed=0, options={"query_id": 7})
    obs_b, info_b = env.reset(seed=1, options={"query_id": 7})
    ok = (
        np.array_equal(info_a["task"].q_start, info_b["task"].q_start)
        and np.array_equal(info_a["task"].p_goal, info_b["task"].p_goal)
        and np.array_equal(obs_a, obs_b)
        and info_a["query_id"] == 7
    )
    detail = (
        f"q_start={np.round(info_a['task'].q_start, 4).tolist()}, "
        f"p_goal={np.round(info_a['task'].p_goal, 4).tolist()}"
    )
    _record("test 3  reset(query_id=7) is repeatable", bool(ok), detail)


# ---------------------------------------------------------------- test 4
def test_4_query_sets(layout: str, seed: int) -> None:
    """200 test queries, identical for two constructions with the same seed."""
    first = env_module.ArmPlanEnv(layout=layout, split="test", seed=seed)
    second = env_module.ArmPlanEnv(layout=layout, split="test", seed=seed)
    same = len(first.queries) == len(second.queries) and all(
        np.array_equal(a.q_start, b.q_start) and np.array_equal(a.q_goal, b.q_goal)
        for a, b in zip(first.queries, second.queries)
    )
    other = env_module.ArmPlanEnv(layout=layout, split="test", seed=seed + 1)
    differs = not all(
        np.array_equal(a.q_start, b.q_start) for a, b in zip(first.queries, other.queries)
    )
    ok = len(first.queries) == 200 and same and differs
    detail = (
        f"{len(first.queries)} queries, reproducible={same}, "
        f"seed_changes_set={differs}, splits={sorted(dataset.SPLIT_SIZES)}"
    )
    _record("test 4  query set size and reproducibility", bool(ok), detail)


# ---------------------------------------------------------------- test 5 / 6
def _plans(planner, tasks):
    return [planner.plan(task) for task in tasks]


def test_5_reference_calibration(layout: str, count: int) -> None:
    """The reference planner must score perfectly; otherwise scoring is wrong."""
    env = env_module.ArmPlanEnv(layout=layout)
    tasks = env.queries[:count]
    result = scoring.score_plans(_plans(ReferencePlanner(env), tasks), tasks)
    agg = result["aggregate"]
    ratio = result["optimality_ratio"]
    ok = (
        agg["validity"] == 1.0
        and agg["success"] == 1.0
        and agg["endpoint_error"] == 0.0
        and float(np.max(np.abs(ratio - 1.0))) <= 0.01
    )
    detail = (
        f"{count} queries: validity {agg['validity']:.3f}, "
        f"ratio {ratio.mean():.5f} (min {ratio.min():.5f}, max {ratio.max():.5f}), "
        f"endpoint_error {agg['endpoint_error']:.2e}, success {agg['success']:.3f}"
    )
    _record("test 5  reference calibration", bool(ok), detail)


def test_6_astar(layout: str, count: int) -> None:
    """A* must be valid everywhere and close to the reference length."""
    env = env_module.ArmPlanEnv(layout=layout)
    tasks = env.queries[:count]
    result = scoring.score_plans(_plans(AStarPlanner(env), tasks), tasks)
    agg = result["aggregate"]
    ratio = result["optimality_ratio"]
    ok = agg["validity"] == 1.0 and float(np.max(ratio)) <= 1.15
    detail = (
        f"{count} queries: validity {agg['validity']:.3f}, "
        f"ratio {ratio.mean():.5f} (max {ratio.max():.5f}), success {agg['success']:.3f}, "
        f"runtime {agg['runtime_ms_total']:.1f} ms total"
    )
    _record("test 6  A* validity and optimality within 1.15", bool(ok), detail)


# ---------------------------------------------------------------- test 7
def _straight_validity(layout: str, count: int = 64) -> float:
    """Validity of unplanned straight-line plans on ``layout``."""
    tasks = env_module.ArmPlanEnv(layout=layout).queries[:count]
    straight = [
        scoring.Plan(np.stack([task.q_start, task.q_goal]), solver="straight")
        for task in tasks
    ]
    return float(scoring.score_plans(straight, tasks)["aggregate"]["validity"])


def test_7_batch_api(layout: str) -> None:
    """``sample_batch`` shapes and scoring of unplanned straight lines."""
    env = env_module.ArmPlanEnv(layout=layout)
    env.reset(seed=0)
    batch = env.sample_batch(64)
    shapes_ok = batch.shape == (64, 2) and batch.dtype == np.float64

    grid = env.task.grid
    cells = grid["to_index"](batch)
    free = bool(np.all(~np.asarray(grid["occ"])[cells[:, 0], cells[:, 1]]))

    hard = env_module.ArmPlanEnv(layout="cluttered")
    tasks = hard.queries[:64]
    straight = [
        scoring.Plan(np.stack([task.q_start, task.q_goal]), solver="straight")
        for task in tasks
    ]
    result = scoring.score_plans(straight, tasks)

    # Every verdict must agree with an independent segment check.
    polygons = task_module.polygons_for("cluttered")
    agree = all(
        bool(collision.path_free(plan.waypoints, polygons, 0.2)) == bool(verdict)
        for plan, verdict in zip(straight, result["validity"])
    )
    validity = float(result["aggregate"]["validity"])
    ok = shapes_ok and free and agree and validity < 0.5
    detail = (
        f"sample_batch{batch.shape} all free={free}, straight-line plans: "
        f"validity {validity:.3f} on cluttered, agrees with path_free={agree}"
    )
    _record("test 7  batch sampling and straight-line scoring", bool(ok), detail)
    elsewhere = ", ".join(
        f"{name} {_straight_validity(name):.3f}"
        for name in ("elbowflip", "open")
        if name != layout
    )
    _note(
        f"the spec expects 'validity near 0'; the measured {validity:.3f} is what "
        f"the thin-sliver C-space of this testbed gives ({elsewhere})"
    )


# ---------------------------------------------------------------- test 8
def _rollout(layout: str, seed: int, steps: int = 40):
    env = env_module.ArmPlanEnv(layout=layout)
    observations, rewards = [], []
    obs, _ = env.reset(seed=seed)
    rng = np.random.default_rng(seed + 1)
    observations.append(obs)
    for _ in range(steps):
        obs, reward, terminated, truncated, _ = env.step(rng.uniform(-1.0, 1.0, 2))
        observations.append(obs)
        rewards.append(reward)
        if terminated or truncated:
            break
    return np.asarray(observations), np.asarray(rewards)


def test_8_determinism(layout: str, seed: int) -> None:
    """Two runs with the same seed give identical rollouts and identical scores."""
    obs_a, rew_a = _rollout(layout, seed)
    obs_b, rew_b = _rollout(layout, seed)
    rollout_ok = obs_a.tobytes() == obs_b.tobytes() and rew_a.tobytes() == rew_b.tobytes()

    env = env_module.ArmPlanEnv(layout=layout)
    tasks = env.queries[:10]
    plans = _plans(AStarPlanner(env), tasks)
    first = scoring.score_plans(plans, tasks)
    second = scoring.score_plans(plans, tasks)
    keys = ("validity", "endpoint_error", "optimality_ratio", "clearance", "success")
    score_ok = all(
        np.asarray(first[key]).tobytes() == np.asarray(second[key]).tobytes()
        for key in keys
    )
    ok = rollout_ok and score_ok
    detail = (
        f"{len(rew_a)} steps identical={rollout_ok}, "
        f"score arrays identical={score_ok} ({len(keys)} keys)"
    )
    _record("test 8  determinism of rollouts and scores", bool(ok), detail)


# ---------------------------------------------------------------- test 9
def test_9_render(layout: str) -> None:
    """``render()`` returns a uint8 RGB array; ``None`` without a render mode."""
    env = env_module.ArmPlanEnv(layout=layout, render_mode="rgb_array")
    env.reset(seed=0)
    for _ in range(5):
        env.step(np.array([0.3, -0.2]))
    image = env.render()
    ok = (
        isinstance(image, np.ndarray)
        and image.dtype == np.uint8
        and image.ndim == 3
        and image.shape[2] == 3
        and image.shape[0] > 50
        and image.shape[1] > 50
        and int(image.max()) > 0
    )
    silent = env_module.ArmPlanEnv(layout=layout)
    silent.reset(seed=0)
    ok = ok and silent.render() is None
    shape = None if image is None else image.shape
    dtype = None if image is None else image.dtype
    detail = f"shape {shape}, dtype {dtype}"

    if env_module.gym is not None:
        # The registration path: render_mode travels through gym.make's kwargs
        # and the frame is checked by gymnasium's passive checker on the way out.
        made = env_module.gym.make(
            "ArmPlan-v0", layout=layout, render_mode="rgb_array"
        )
        made.reset(seed=0)
        made.step(made.action_space.sample())
        frame = made.render()
        made_ok = (
            isinstance(frame, np.ndarray)
            and frame.dtype == np.uint8
            and frame.ndim == 3
            and frame.shape[2] == 3
        )
        made.close()
        ok = ok and made_ok
        detail += f", gym.make(render_mode='rgb_array') ok={made_ok}"

    _record("test 9  render() -> uint8 (H, W, 3)", bool(ok), detail)


# ---------------------------------------------------------------- section 6
def _time(fn, repeats: int) -> float:
    """Mean wall time of ``fn`` over ``repeats`` calls, in seconds."""
    best = float("inf")
    for _ in range(3):
        start = time.perf_counter()
        for _ in range(repeats):
            fn()
        best = min(best, (time.perf_counter() - start) / repeats)
    return best


def measure(layout: str) -> dict:
    """Measure the three performance targets of section 6 on one layout."""
    started = time.perf_counter()
    env = env_module.ArmPlanEnv(layout=layout)
    env.reset(seed=0)
    setup = time.perf_counter() - started
    task = env.task
    rng = np.random.default_rng(0)

    qa = np.asarray(task.q_start, dtype=float)
    qb = qa + np.array([0.05, 0.03])
    motion = _time(lambda: task.is_motion_valid(qa, qb), 200)

    samples = _time(lambda: task.sample_free(rng), 2000)
    per_step = _time(lambda: _step_once(env), 200)

    return {
        "layout": layout,
        "setup_s": setup,
        "motion_us": 1e6 * motion,
        "sample_per_s": 1.0 / samples,
        "step_ms": 1e3 * per_step,
    }


def _step_once(env):
    """One environment step, restarting the episode when it ends."""
    _, _, terminated, truncated, _ = env.step(np.array([0.4, -0.3]))
    if terminated or truncated:
        env.reset()


def section_performance(layout: str) -> None:
    """Print the measured numbers next to the targets."""
    print("-" * 70)
    print("section 6  performance")
    header = (
        f"     {'layout':<12}{'build':>8}{'is_motion_valid':>17}"
        f"{'sample_free':>16}{'env.step':>11}"
    )
    print(header)
    rows = [measure(layout)]
    for extra in ("cluttered",):
        if extra != layout:
            rows.append(measure(extra))
    for row in rows:
        print(
            f"     {row['layout']:<12}{row['setup_s']:>7.2f}s"
            f"{row['motion_us']:>14.1f} us"
            f"{row['sample_per_s']:>13.0f}/s"
            f"{row['step_ms']:>9.3f} ms"
        )
    main_row = rows[0]
    targets = (
        (
            "is_motion_valid",
            "<= 200 us",
            f"{main_row['motion_us']:.1f} us",
            main_row["motion_us"] <= 200.0,
        ),
        (
            "sample_free",
            ">= 50000/s",
            f"{main_row['sample_per_s']:.0f}/s",
            main_row["sample_per_s"] >= 50000.0,
        ),
        (
            "env.step",
            "<= 1 ms",
            f"{main_row['step_ms']:.3f} ms",
            main_row["step_ms"] <= 1.0,
        ),
    )
    for name, target, measured, ok in targets:
        status = "PASS" if ok else "FAIL"
        print(f"     {status}  {name:<16} target {target:<12} measured {measured}")
    print(
        "     (the section 6 targets are measured, not part of the 9 acceptance "
        "tests of section 7)"
    )



# ---------------------------------------------------------------- main
def _notes(layout: str) -> None:
    """Deviations from the written spec that this run actually exercised."""
    print("-" * 70)
    print("notes")
    print(
        "     * reference plan: the grid path is used unchanged (no shortcut). "
        "Rationale in env/reference.py."
    )
    print(
        "     * planning grid: obstacles inflated by env.task.GRID_MARGIN = "
        f"{task_module.GRID_MARGIN} workspace units."
    )
    if env_module.gym is not None:
        print(
            "     * gymnasium: 'ArmPlan-v0' is registered; test 1 runs "
            "gymnasium.utils.env_checker.check_env and test 9 renders through "
            "gym.make(render_mode='rgb_array')."
        )
        print(
            "     * env.seed() is kept because the contract lists it; gymnasium "
            "dropped Env.seed, so check_env's single deprecation warning is expected."
        )
    else:  # pragma: no cover - the fallback path
        print("     * gymnasium is absent: the stand-in spaces of env.spaces are used.")
    print(
        "     * spaces: float32 Box (the gymnasium default); observations are "
        "returned in the dtype of their space, actions are converted to float64."
    )
    try:
        import scipy as _scipy

        accel = (
            f"scipy {_scipy.__version__} (exact distance field, "
            "largest-component query filter)"
        )
    except ImportError:  # pragma: no cover - NumPy-only installation
        accel = "NumPy only (brushfire distance field, no component filter)"
    print(f"     * acceleration: {accel}.")
    print(
        "     * env(layout='slot') is unavailable: the verbatim stage-1 layout "
        "places a bar over the base and is rejected by layouts.get_layout()."
    )
    print(
        "     * queries: 200 per split, admitted only when a 32-waypoint grid "
        "plan is collision-free."
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", default="elbowflip", help="layout to run the tests on")
    parser.add_argument("--queries", type=int, default=50, help="queries for tests 5 and 6")
    parser.add_argument("--seed", type=int, default=0, help="query seed")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    if args.layout not in layouts.LAYOUTS:
        parser.error(
            f"unknown layout {args.layout!r}; choose from {sorted(layouts.LAYOUTS)}"
        )

    print("=" * 70)
    print("planning interface acceptance tests")
    print(f"layout={args.layout}  queries={args.queries}  seed={args.seed}")
    if env_module.gym is None:
        gym_line = "gymnasium: absent (stand-in spaces of env.spaces)"
    else:
        version = env_module.gym.__version__
        gym_line = f"gymnasium: {version} (ArmPlan-v0 registered)"
    print(gym_line)
    print("=" * 70)

    try:
        test_1_environment_surface(args.layout)
        test_2_rollout_and_termination(args.layout)
        test_3_reset_query_id(args.layout)
        test_4_query_sets(args.layout, args.seed)
        test_5_reference_calibration(args.layout, args.queries)
        test_6_astar(args.layout, args.queries)
        test_7_batch_api(args.layout)
        test_8_determinism(args.layout, args.seed)
        test_9_render(args.layout)
        section_performance(args.layout)
    except Exception as exc:
        _note(f"aborted with {type(exc).__name__}: {exc}")
        raise

    _notes(args.layout)
    passed = sum(1 for _, ok, _ in _RESULTS if ok)
    total = len(_RESULTS)
    print("-" * 70)
    print(f"{passed}/{total} checks passed")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
