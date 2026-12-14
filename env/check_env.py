#!/usr/bin/env python3
"""Acceptance tests for the two-link arm testbed.

Run with the project environment::

    /home/hamid/miniconda3/envs/ensc887/bin/python env/check_env.py

Every test prints one ``PASS``/``FAIL`` line and a final summary; the exit
status is non-zero when any test fails.  The tests are added stage by stage,
so after stage 1 this file covers tests 1--4 of the task.
"""

from __future__ import annotations

import sys
from pathlib import Path

# ``python env/check_env.py`` puts ``env/`` on sys.path, not the repo root, so
# the ``env`` package itself would be invisible; add the root in that case.
if __package__ in (None, ""):  # pragma: no cover - only for direct runs
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402  (imports follow the sys.path bootstrap)

from env import collision, kinematics, layouts  # noqa: E402

_RESULTS: list[tuple[str, bool, str]] = []


def _record(label: str, ok: bool, detail: str = "") -> None:
    """Print one result line and remember it for the summary."""
    _RESULTS.append((label, ok, detail))
    status = "PASS" if ok else "FAIL"
    tail = f"   [{detail}]" if detail else ""
    print(f"[{len(_RESULTS):2d}] {status}  {label}{tail}", flush=True)


def _circular_error(a, b) -> float:
    """Largest absolute joint difference, treating angles modulo 2*pi."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    diff = (a - b + np.pi) % (2.0 * np.pi) - np.pi
    return float(np.max(np.abs(diff)))


def test_1_fk_ik_roundtrip() -> None:
    """FK/IK round trip over 1000 random configurations."""
    rng = np.random.default_rng(0)
    qs = rng.uniform(-np.pi, np.pi, size=(1000, 2))

    elbow, tips = kinematics.fk(qs)
    worst = 0.0
    missing = 0
    for q, p in zip(qs, tips):
        solutions = kinematics.ik(p)
        if not solutions:
            missing += 1
            continue
        worst = max(worst, min(_circular_error(s, q) for s in solutions))

    # The base is fixed at the origin and arm_points must expose it.
    points = kinematics.arm_points(qs[0])
    shape_ok = points.shape == (3, 2) and np.allclose(points[0], 0.0)

    # Targets outside the reachable annulus must report no solution.
    unreachable = [kinematics.ik(p) for p in ((3.0, 0.0), (-2.5, 2.5))]

    ok = missing == 0 and worst <= 1e-6 and shape_ok and not any(unreachable)
    detail = f"max_err={worst:.2e}, unreachable_ok={not any(unreachable)}"
    if missing:
        detail += f", missing={missing}"
    if not shape_ok:
        detail += f", arm_points.shape={points.shape}"
    _record("test 1  FK/IK round trip (1000 configs)", ok, detail)


def test_2_collision_vs_bruteforce() -> None:
    """`config_free` agrees with 200-point-per-link brute force."""
    rng = np.random.default_rng(1)
    n_cfg = 200
    n_samples = 200
    qs = rng.uniform(-np.pi, np.pi, size=(n_cfg, 2))
    t = np.linspace(0.0, 1.0, n_samples)[:, None]

    mismatches = 0
    checked = 0
    for name, raw in layouts.LAYOUTS.items():
        polygons = [np.asarray(poly, dtype=float) for poly in raw]
        elbow, tip = kinematics.fk(qs)
        base = np.zeros_like(elbow)

        # Brute force: dense samples along both links.
        hit = np.zeros(n_cfg, dtype=bool)
        for poly in polygons:
            for a, b in ((base, elbow), (elbow, tip)):
                pts = a[:, None, :] + t[None, :, :] * (b - a)[:, None, :]
                flat = pts.reshape(-1, 2)
                inside = collision._points_in_polygon(flat, poly)
                hit |= inside.reshape(n_cfg, n_samples).any(axis=1)

        fast = np.array(
            [collision.config_free(q, polygons) for q in qs], dtype=bool
        )
        checked += n_cfg
        # ``hit`` marks collisions, ``fast`` marks free configurations.
        mismatches += int(np.count_nonzero(hit != ~fast))

    ok = mismatches == 0
    detail = f"{checked} configs x {len(layouts.LAYOUTS)} layouts, mismatches={mismatches}"
    _record("test 2  collision vs 200-point brute force", ok, detail)


def test_3_open_layout_is_free() -> None:
    """The empty layout yields an all-free 360x360 occupancy mask."""
    occupancy = collision.cspace_occupancy(layouts.get_layout("open"))
    n_occupied = int(np.count_nonzero(occupancy))
    ok = occupancy.shape == (360, 360) and n_occupied == 0
    detail = f"shape={occupancy.shape}, occupied={n_occupied}"
    _record("test 3  open layout: cspace entirely free", ok, detail)


def test_4_layout_occupancy_fraction() -> None:
    """Each obstacle layout occupies a sane fraction of configuration space."""
    failures: list[str] = []
    notes: list[str] = []
    for name in sorted(layouts.LAYOUTS):
        if name == "open":
            continue
        try:
            polygons = layouts.get_layout(name)
        except ValueError as exc:  # layout rejected by validate_polygons
            failures.append(f"{name}: rejected ({exc})")
            continue
        fraction = float(collision.cspace_occupancy(polygons).mean())
        notes.append(f"{name}={fraction:.3f}")
        if not 0.05 < fraction < 0.60:
            failures.append(f"{name}: fraction {fraction:.4f} outside (0.05, 0.60)")

    ok = not failures
    detail = ", ".join(notes)
    if failures:
        detail += " || " + "; ".join(failures)
    _record("test 4  cspace occupancy fraction in (0.05, 0.60)", ok, detail)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    del argv

    test_1_fk_ik_roundtrip()
    test_2_collision_vs_bruteforce()
    test_3_open_layout_is_free()
    test_4_layout_occupancy_fraction()

    passed = sum(1 for _, ok, _ in _RESULTS if ok)
    total = len(_RESULTS)
    print("-" * 70)
    print(f"{passed}/{total} tests passed")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
