"""Forward and inverse kinematics of a planar two-link arm.

The base is fixed at the origin.  Link lengths are both 1.0.  The joint
configuration is ``q = (q1, q2)`` in radians, where ``q1`` is the absolute
angle of the first link and ``q2`` is the relative angle at the elbow.

All functions accept batched arrays where this is natural: an array of shape
``(..., 2)`` is interpreted as a batch of configurations.
"""

from __future__ import annotations

import numpy as np

#: Length of the first link.
L1 = 1.0
#: Length of the second link.
L2 = 1.0


def _wrap_to_pi(angle: np.ndarray | float) -> np.ndarray:
    """Return ``angle`` wrapped into ``[-pi, pi)``."""
    return (np.asarray(angle, dtype=float) + np.pi) % (2.0 * np.pi) - np.pi


def fk(q):
    """Forward kinematics.

    Parameters
    ----------
    q : array_like
        Joint configuration with last dimension 2.  A single configuration
        ``(2,)`` or a batch ``(..., 2)`` is accepted.

    Returns
    -------
    elbow, tip : np.ndarray
        Elbow and end-effector positions.  For a single configuration both
        are shape ``(2,)``; for a batch they have shape ``(..., 2)``.
    """
    q = np.asarray(q, dtype=float)
    if q.ndim < 1 or q.shape[-1] != 2:
        raise ValueError("q must have shape (2,) or (..., 2)")

    single = q.ndim == 1
    qq = q.reshape(1, 2) if single else q.reshape(-1, 2)
    q1 = qq[:, 0]
    q12 = q1 + qq[:, 1]

    elbow = np.stack([L1 * np.cos(q1), L1 * np.sin(q1)], axis=-1)
    tip = elbow + np.stack([L2 * np.cos(q12), L2 * np.sin(q12)], axis=-1)

    if single:
        return elbow[0], tip[0]
    return elbow.reshape(q.shape), tip.reshape(q.shape)


def arm_points(q):
    """Return the three characteristic points of the arm.

    The result is ``[base, elbow, tip]`` with shape ``(3, 2)`` for a single
    configuration, or ``(..., 3, 2)`` for a batch.
    """
    elbow, tip = fk(q)
    q = np.asarray(q, dtype=float)
    if q.ndim == 1:
        return np.stack([np.zeros(2), elbow, tip], axis=0)
    base = np.zeros_like(elbow)
    return np.stack([base, elbow, tip], axis=-2)


def ik(p):
    """Inverse kinematics for an end-effector position.

    Parameters
    ----------
    p : array_like
        Target position ``(x, y)``.

    Returns
    -------
    list of np.ndarray
        Up to two joint configurations, each of shape ``(2,)``, whose forward
        kinematics reproduces ``p`` (to numerical precision).  Unreachable
        targets return an empty list.
    """
    p = np.asarray(p, dtype=float).reshape(-1)
    if p.shape != (2,):
        raise ValueError("p must contain exactly two coordinates")
    x, y = p

    r2 = float(x * x + y * y)
    r_max = L1 + L2
    r_min = abs(L1 - L2)

    if r2 > r_max * r_max + 1e-9:
        return []
    if r2 < r_min * r_min - 1e-9:
        return []

    c2 = (r2 - L1 * L1 - L2 * L2) / (2.0 * L1 * L2)
    c2 = float(np.clip(c2, -1.0, 1.0))
    beta = float(np.arccos(c2))

    solutions: list[np.ndarray] = []
    for sign in (1.0, -1.0):
        q2 = sign * beta
        q1 = float(np.arctan2(y, x)) - float(
            np.arctan2(L2 * np.sin(q2), L1 + L2 * np.cos(q2))
        )
        q = np.array([_wrap_to_pi(q1), _wrap_to_pi(q2)], dtype=float)

        # Verify that this solution really reproduces the target.  This also
        # protects against round-off at the workspace boundary.
        _, tip = fk(q)
        if float(np.max(np.abs(tip - p))) > 1e-9:
            continue

        # The two elbow branches coincide at the singular configurations
        # q2 = 0 and q2 = +/- pi; report such a solution only once.
        if any(
            float(np.max(np.abs(_wrap_to_pi(solution - q)))) < 1e-12
            for solution in solutions
        ):
            continue
        solutions.append(q)

    return solutions
