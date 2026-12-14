#!/usr/bin/env python3
"""Acceptance tests for the layout-level planning surface.

Run with the project environment::

    /home/hamid/miniconda3/envs/diffplan/bin/python env/check_planning_api.py
    /home/hamid/miniconda3/envs/diffplan/bin/python env/check_planning_api.py --layout cluttered

Every test prints one ``PASS``/``FAIL`` line; test 7 prints the measured
performance next to its targets.  The exit status is non-zero when any test
fails.  Test 8 runs first so that the "built once" check sees a cold cache.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# ``python env/check_planning_api.py`` puts ``env/`` on sys.path, not the repo
# root, so the ``env`` package itself would be invisible; add the root.
if __package__ in (None, ""):  # pragma: no cover - only for direct runs
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402  (imports follow the sys.path bootstrap)

from env import cspace as cspace_module  # noqa: E402
from env import env as env_module  # noqa: E402
from env import layouts  # noqa: E402
from env import task as task_module  # noqa: E402

_RESULTS: list[tuple[str, bool, str]] = []


def _record(label: str, ok: bool, detail: str = "") -> None:
    """Print one result line and remember it for the summary."""
    _RESULTS.append((label, bool(ok), detail))
    status = "PASS" if ok else "FAIL"
    tail = f"   [{detail}]" if detail else ""
    print(f"[{len(_RESULTS):2d}] {status}  {label}{tail}", flush=True)


def _note(text: str) -> None:
    print(f"     note  {text}", flush=True)


def _valid_layouts() -> list[str]:
    """Layouts that ``layouts.get_layout`` accepts (``slot`` is rejected)."""
    names: list[str] = []
    for name in sorted(layouts.LAYOUTS):
        try:
            layouts.get_layout(name)
        except ValueError:
            continue
        names.append(name)
    return names


# ---------------------------------------------------------------- test 8
def test_8_cspace_cached(layout: str) -> None:
    """``env.cspace`` is built once and every read returns the same object."""
    calls: list[int] = []
    original = cspace_module.Cspace.__dict__["from_occupancy"]

    def counting(cls, *args, **kwargs):
        calls.append(1)
        return original.__func__(cls, *args, **kwargs)

    cspace_module.Cspace.from_occupancy = classmethod(counting)
    try:
        env = env_module.ArmPlanEnv(layout=layout)
        first = env.cspace
        second = env.cspace
    finally:
        cspace_module.Cspace.from_occupancy = original

    ok = (
        first is second
        and first is task_module.cspace_for(layout)
        and len(calls) == 1
    )
    detail = f"identity={first is second}, builds={len(calls)}"
    _record("test 8  env.cspace is built once per layout", ok, detail)


# ---------------------------------------------------------------- test 1
def test_1_occupancy(layout: str) -> None:
    """Occupied fraction in (0.05, 0.60); ``open`` is entirely free."""
    failures: list[str] = []
    notes: list[str] = []
    for name in _valid_layouts():
        cs = task_module.cspace_for(name)
        fraction = float(cs.occ.mean())
        notes.append(f"{name}={fraction:.3f}")
        if name == "open":
            if cs.occ.any():
                failures.append(f"open: {int(cs.occ.sum())} occupied cells")
        elif not 0.05 < fraction < 0.60:
            failures.append(f"{name}: {fraction:.4f} outside (0.05, 0.60)")

    open_cs = task_module.cspace_for("open")
    open_ok = not bool(open_cs.occ.any())
    ok = not failures and open_ok
    detail = ", ".join(notes)
    if failures:
        detail += " || " + "; ".join(failures)
    _record("test 1  occupancy fraction and empty open layout", ok, detail)


# ---------------------------------------------------------------- test 2
def test_2_index_roundtrip(layout: str) -> None:
    """``config_to_index(index_to_config(i, j)) == (i, j)`` for 1000 cells."""
    cs = task_module.cspace_for(layout)
    n = cs.n
    rng = np.random.default_rng(0)
    cells = rng.integers(0, n, size=(1000, 2))
    worst = 0
    for i, j in cells:
        q = cspace_module.index_to_config(int(i), int(j), n)
        ri, rj = cspace_module.config_to_index(q, n)
        worst += int((ri, rj) != (int(i), int(j)))
    ok = worst == 0
    _record(
        "test 2  grid cell <-> configuration round trip",
        ok,
        f"{len(cells)} cells on {layout}, mismatches={worst}",
    )


# ---------------------------------------------------------------- test 3
def test_3_state_validity(layout: str) -> None:
    """``Cspace.occ`` and ``Task.is_state_valid`` agree on 500 configs."""
    env = env_module.ArmPlanEnv(layout=layout)
    env.reset(seed=0, options={"query_id": 0})
    task = env.task
    cs = env.cspace
    rng = np.random.default_rng(1)
    qs = rng.uniform(-np.pi, np.pi, size=(500, 2))
    mismatches = 0
    for q in qs:
        i, j = cspace_module.config_to_index(q, cs.n)
        mismatches += int(bool(cs.occ[i, j]) == task.is_state_valid(q))
    ok = mismatches == 0
    _record(
        "test 3  occ and is_state_valid agree (500 configs)",
        ok,
        f"{len(qs)} configs on {layout}, mismatches={mismatches}",
    )


# ---------------------------------------------------------------- test 4
def test_4_reference_paths() -> None:
    """Every one of the 200 reference plans is collision-free."""
    rows: list[str] = []
    ok = True
    for name in _valid_layouts():
        env = env_module.ArmPlanEnv(layout=name)
        tasks = env.queries[:200]
        free = 0
        for task in tasks:
            free += int(task.path_free(task.reference_path()))
        rows.append(f"{name}={free}/{len(tasks)}")
        ok = ok and free == len(tasks)
    _record("test 4  reference path is path_free on 200 queries", ok, ", ".join(rows))


# ---------------------------------------------------------------- test 5
def test_5_sdf45() -> None:
    """``sdf45`` has the coarse shape and preserves the free fraction."""
    rows: list[str] = []
    ok = True
    half = 0.5 * cspace_module.SDF_CLIP
    for name in _valid_layouts():
        cs = task_module.cspace_for(name)
        full = float(np.mean(cs.sdf >= half))
        coarse = float(np.mean(cs.sdf45 >= 0.5))
        diff = 100.0 * abs(coarse - full)
        shape_ok = cs.sdf45.shape == (45, 45)
        cond_ok = cs.cond_map().shape == (2025,)
        rows.append(f"{name}: full={full:.3f} coarse={coarse:.3f} ({diff:.1f}pp)")
        ok = ok and shape_ok and cond_ok and diff <= 5.0
    _record(
        "test 5  sdf45 (45, 45) free fraction within 5% of full",
        ok,
        ", ".join(rows),
    )


# ---------------------------------------------------------------- test 6
def test_6_graph() -> None:
    """The graph has shape ``(n*n, n*n)`` and connects random free cells."""
    from scipy.sparse import csgraph

    rows: list[str] = []
    ok = True
    for name in _valid_layouts():
        cs = task_module.cspace_for(name)
        graph = cs.graph
        size = cs.n * cs.n
        shape_ok = graph.shape == (size, size)

        _, labels = csgraph.connected_components(graph, directed=False)
        sizes = np.bincount(labels)
        occupied = np.ones(size, dtype=bool)
        occupied[cs.free_idx] = False
        sizes[labels[occupied]] = 0  # isolated occupied nodes are not components
        biggest = int(np.argmax(sizes))
        pool = cs.free_idx[labels[cs.free_idx] == biggest]

        rng = np.random.default_rng(2)
        pairs = pool[rng.integers(0, len(pool), size=(20, 2))]
        finite = 0
        for start, goal in pairs:
            distance = csgraph.dijkstra(
                graph, directed=False, indices=int(start), min_only=True
            )
            finite += int(np.isfinite(distance[int(goal)]))
        rows.append(f"{name}:{finite}/{len(pairs)}")
        ok = ok and shape_ok and finite == len(pairs)

    _record(
        "test 6  graph (n*n, n*n) and 20 reachable free pairs",
        ok,
        ", ".join(rows),
    )


# ---------------------------------------------------------------- test 7
def _time(fn, repeats: int) -> float:
    """Mean wall time of ``fn`` over ``repeats`` calls, in seconds."""
    best = float("inf")
    for _ in range(3):
        start = time.perf_counter()
        for _ in range(repeats):
            fn()
        best = min(best, (time.perf_counter() - start) / repeats)
    return best


def _step_once(env) -> None:
    """One environment step, restarting the episode when it ends."""
    _, _, terminated, truncated, _ = env.step(np.zeros(2))
    if terminated or truncated:
        env.reset()


def test_7_performance(layout: str) -> None:
    """Print the planning-surface performance numbers next to their targets.

    As in ``env/check_env_api.py`` section 6 these numbers are measured, not
    part of the acceptance count: the 0.2 degree motion check is inherently
    slower on the five-obstacle ``cluttered`` layout.
    """
    env = env_module.ArmPlanEnv(layout=layout)
    env.reset(seed=0)
    task = env.task
    qa = np.asarray(task.q_start, dtype=float)
    qb = qa + np.array([0.05, 0.03])
    rng = np.random.default_rng(0)

    motion_us = 1e6 * _time(lambda: task.is_motion_valid(qa, qb), 200)
    sample_per_s = 1.0 / _time(lambda: task.sample_free(rng), 2000)
    step_ms = 1e3 * _time(lambda: _step_once(env), 200)

    print("-" * 70)
    print("test 7  performance (measured, not part of the acceptance count)")
    targets = (
        ("is_motion_valid", "<= 200 us", f"{motion_us:.1f} us", motion_us <= 200.0),
        ("sample_free", ">= 50000/s", f"{sample_per_s:.0f}/s", sample_per_s >= 50000.0),
        ("env.step", "<= 1 ms", f"{step_ms:.3f} ms", step_ms <= 1.0),
    )
    for name, target, measured, ok in targets:
        print(
            f"     {'PASS' if ok else 'FAIL'}  {name:<16} target {target:<12} "
            f"measured {measured}",
            flush=True,
        )


# ---------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--layout", default="elbowflip", help="layout for tests 2, 3 and 7"
    )
    parser.add_argument("--seed", type=int, default=0, help="query seed")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    if args.layout not in layouts.LAYOUTS:
        parser.error(
            f"unknown layout {args.layout!r}; choose from {sorted(layouts.LAYOUTS)}"
        )

    print("=" * 70)
    print("planning-surface acceptance tests")
    print(f"layout={args.layout}  seed={args.seed}")
    print("=" * 70)

    try:
        # Cached-surface test first: the cache must be cold.
        test_8_cspace_cached(args.layout)
        test_1_occupancy(args.layout)
        test_2_index_roundtrip(args.layout)
        test_3_state_validity(args.layout)
        test_4_reference_paths()
        test_5_sdf45()
        test_6_graph()
        test_7_performance(args.layout)
    except Exception as exc:  # pragma: no cover - only on a real failure
        import traceback

        traceback.print_exc()
        print(f"aborted: {type(exc).__name__}: {exc}")
        return 1

    passed = sum(1 for _, ok, _ in _RESULTS if ok)
    total = len(_RESULTS)
    print("-" * 70)
    print(f"{passed}/{total} acceptance tests passed (performance printed above)")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())


