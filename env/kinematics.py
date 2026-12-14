import numpy as np

L1 = 1.0
L2 = 1.0


def _wrap_to_pi(angle):
    return (np.asarray(angle, dtype=float) + np.pi) % (2.0 * np.pi) - np.pi


def _batch(q):
    q = np.asarray(q, dtype=float)
    if q.ndim < 1 or q.shape[-1] != 2:
        raise ValueError('q must have shape (2,) or (..., 2)')

    return q, q.ndim == 1


def fk(q):
    q, single = _batch(q)
    qq = q.reshape(-1, 2)
    q1 = qq[:, 0]
    q12 = q1 + qq[:, 1]

    elbow = np.stack([L1 * np.cos(q1), L1 * np.sin(q1)], axis=-1)
    tip = elbow + np.stack([L2 * np.cos(q12), L2 * np.sin(q12)], axis=-1)

    if single:
        return elbow[0], tip[0]

    return elbow.reshape(q.shape), tip.reshape(q.shape)


def arm_points(q):
    elbow, tip = fk(q)
    q = np.asarray(q, dtype=float)

    if q.ndim == 1:
        return np.stack([np.zeros(2), elbow, tip], axis=0)

    base = np.zeros_like(elbow)
    return np.stack([base, elbow, tip], axis=-2)


def _same(a, b):
    return float(np.max(np.abs(_wrap_to_pi(a - b)))) < 1e-12


def _add_branch(q1, q2, p, solutions):
    q = np.array([_wrap_to_pi(q1), _wrap_to_pi(q2)], dtype=float)

    _, tip = fk(q)
    if float(np.max(np.abs(tip - p))) > 1e-9:
        return

    if any(_same(q, other) for other in solutions):
        return

    solutions.append(q)


def ik(p):
    p = np.asarray(p, dtype=float).reshape(-1)
    if p.shape != (2,):
        raise ValueError('p must contain exactly two coordinates')

    x, y = p
    r2 = float(x * x + y * y)
    r_min = abs(L1 - L2)
    r_max = L1 + L2
    if r2 > r_max * r_max + 1e-9 or r2 < r_min * r_min - 1e-9:
        return []

    c2 = (r2 - L1 * L1 - L2 * L2) / (2.0 * L1 * L2)
    c2 = float(np.clip(c2, -1.0, 1.0))
    beta = float(np.arccos(c2))
    base = float(np.arctan2(y, x))

    solutions = []
    for sign in (1.0, -1.0):
        q2 = sign * beta
        q1 = base - float(np.arctan2(L2 * np.sin(q2), L1 + L2 * np.cos(q2)))
        _add_branch(q1, q2, p, solutions)

    return solutions
