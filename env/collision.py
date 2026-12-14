"""Collision checking for the planar two-link arm.

The arm consists of two closed line segments: ``base -> elbow`` and
``elbow -> tip``.  A configuration is in collision when either link touches or
penetrates an obstacle polygon.  Touching the boundary counts as a collision.

The batched helpers are vectorised over configurations; only the (small) loop
over polygon edges is written in Python.
"""

from __future__ import annotations

import numpy as np

from .kinematics import L1, L2, fk

__all__ = [
    "config_free",
    "path_free",
    "segment_polygon_hit",
    "cspace_occupancy",
]

_EPS = 1e-12


def _cross(u, v):
    return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]


def _point_segment_distance(points, a, b):
    """Distance from one or more points to the segment ``a``--``b``."""
    points = np.asarray(points, dtype=float)
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    ab = b - a
    diff = points - a
    # Elementwise arithmetic (rather than ``np.dot``) so that ``a`` and ``b``
    # may themselves be batches of segment endpoints.
    denom = ab[..., 0] ** 2 + ab[..., 1] ** 2
    safe = np.where(denom > 0.0, denom, 1.0)
    t = (diff[..., 0] * ab[..., 0] + diff[..., 1] * ab[..., 1]) / safe
    t = np.where(denom > 0.0, t, 0.0)
    t = np.clip(t, 0.0, 1.0)[..., None]
    projection = a + t * ab
    return np.linalg.norm(points - projection, axis=-1)


def _segment_segment_distance(a, b, c, d):
    """Minimum distance between segments ``a``--``b`` and ``c``--``d``."""
    return np.minimum.reduce(
        [
            _point_segment_distance(a, c, d),
            _point_segment_distance(b, c, d),
            _point_segment_distance(c, a, b),
            _point_segment_distance(d, a, b),
        ]
    )


def _segment_edge_hit(a, b, c, d):
    """Vectorised closed segment/segment intersection test.

    All arguments are broadcast-compatible arrays with last dimension 2.
    The test is inclusive: touching endpoints or collinear overlap count as
    intersections.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    c = np.asarray(c, dtype=float)
    d = np.asarray(d, dtype=float)

    ab = b - a
    cd = d - c
    d1 = _cross(ab, c - a)
    d2 = _cross(ab, d - a)
    d3 = _cross(cd, a - c)
    d4 = _cross(cd, b - c)

    # Bounding-box rejection first; it is cheap and avoids most orientation
    # tests for far-away edges.
    lo_x = np.maximum(np.minimum(a[..., 0], b[..., 0]), np.minimum(c[..., 0], d[..., 0]))
    hi_x = np.minimum(np.maximum(a[..., 0], b[..., 0]), np.maximum(c[..., 0], d[..., 0]))
    lo_y = np.maximum(np.minimum(a[..., 1], b[..., 1]), np.minimum(c[..., 1], d[..., 1]))
    hi_y = np.minimum(np.maximum(a[..., 1], b[..., 1]), np.maximum(c[..., 1], d[..., 1]))
    bbox = (lo_x <= hi_x + _EPS) & (lo_y <= hi_y + _EPS)

    straddle_ab = (d1 * d2 <= _EPS) & (d3 * d4 <= _EPS)
    return bbox & straddle_ab


def _points_in_polygon(points, poly):
    """Vectorised ray-casting test for closed points.

    Points strictly on the boundary are not guaranteed to be reported; the
    segment tests catch boundary contact in :func:`_segments_hit_polygon`.
    """
    points = np.asarray(points, dtype=float)
    poly = np.asarray(poly, dtype=float)
    shape = points.shape[:-1]
    x = points[..., 0]
    y = points[..., 1]
    inside = np.zeros(shape, dtype=bool)
    n = len(poly)
    for k in range(n):
        x1, y1 = poly[k]
        x2, y2 = poly[(k + 1) % n]
        if y1 == y2:
            continue
        crosses = (y1 > y) != (y2 > y)
        x_intersect = x1 + (x2 - x1) * (y - y1) / (y2 - y1)
        inside ^= crosses & (x < x_intersect)
    return inside


def _segments_hit_polygon(a, b, poly, margin: float = 0.0):
    """Vectorised test: do segments ``a``--``b`` hit a polygon?

    ``a`` and ``b`` may have any broadcast-compatible shape with last
    dimension 2.  The polygon is treated as closed.  With a positive
    ``margin`` the obstacle is inflated by that distance.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    poly = np.asarray(poly, dtype=float)

    shape = np.broadcast_shapes(a.shape[:-1], b.shape[:-1])
    flat_a = np.broadcast_to(a, shape + (2,)).reshape(-1, 2)
    flat_b = np.broadcast_to(b, shape + (2,)).reshape(-1, 2)

    hit = np.zeros(flat_a.shape[0], dtype=bool)
    if len(poly) < 3:
        return hit.reshape(shape)

    n = len(poly)
    for k in range(n):
        c = poly[k]
        d = poly[(k + 1) % n]
        hit |= _segment_edge_hit(flat_a, flat_b, c, d)

    # A link can lie completely inside a polygon without crossing its
    # boundary; checking both endpoints covers that case.  If the segment
    # boundary does not intersect the polygon, an endpoint inside implies the
    # whole segment is inside.
    hit |= _points_in_polygon(flat_a, poly)
    hit |= _points_in_polygon(flat_b, poly)

    if margin > 0.0:
        distance = np.full(flat_a.shape[0], np.inf)
        for k in range(n):
            c = poly[k]
            d = poly[(k + 1) % n]
            distance = np.minimum(
                distance, _segment_segment_distance(flat_a, flat_b, c, d)
            )
        hit |= distance <= float(margin)

    return hit.reshape(shape)


def segment_polygon_hit(a, b, poly, margin: float = 0.0) -> bool:
    """Return whether the segment ``a``--``b`` intersects a polygon.

    Parameters
    ----------
    a, b : array_like
        Segment endpoints, shape ``(2,)``.
    poly : array_like
        Obstacle polygon, shape ``(K, 2)``, simple and closed.
    margin : float, optional
        Non-negative inflation radius for the obstacle.
    """
    a = np.asarray(a, dtype=float).reshape(-1)
    b = np.asarray(b, dtype=float).reshape(-1)
    poly = np.asarray(poly, dtype=float)
    if a.shape != (2,) or b.shape != (2,):
        raise ValueError("a and b must contain exactly two coordinates")
    if margin < 0.0:
        raise ValueError("margin must be non-negative")
    if len(poly) < 3:
        return False
    return bool(_segments_hit_polygon(a, b, poly, margin))


def _configs_free_batch(qs, polygons, margin: float = 0.0) -> bool:
    """True if every configuration in ``qs`` is collision-free."""
    qs = np.asarray(qs, dtype=float)
    if qs.ndim != 2 or qs.shape[1] != 2:
        raise ValueError("qs must have shape (N, 2)")
    if len(qs) == 0:
        return True
    elbow, tip = fk(qs)
    base = np.zeros_like(elbow)
    for poly in polygons:
        poly = np.asarray(poly, dtype=float)
        if len(poly) < 3:
            continue
        if np.any(_segments_hit_polygon(base, elbow, poly, margin)):
            return False
        if np.any(_segments_hit_polygon(elbow, tip, poly, margin)):
            return False
    return True


def config_free(q, polygons, margin: float = 0.0) -> bool:
    """Return whether a single configuration is collision-free.

    The base link is checked as well: obstacles are not allowed to contain the
    base, but a positive ``margin`` may legitimately touch it.
    """
    q = np.asarray(q, dtype=float).reshape(-1)
    if q.shape != (2,):
        raise ValueError("q must contain exactly two joint angles")
    if margin < 0.0:
        raise ValueError("margin must be non-negative")
    return _configs_free_batch(q[None, :], polygons, margin)


def path_free(qs, polygons, step_deg: float = 0.2) -> bool:
    """Check a densely interpolated joint-space path for collisions.

    Every segment is subdivided into steps no larger than ``step_deg``
    (degrees, measured in the maximum absolute joint coordinate) and all
    samples must be free.
    """
    qs = np.asarray(qs, dtype=float)
    if qs.ndim != 2 or qs.shape[1] != 2:
        raise ValueError("qs must have shape (N, 2)")
    if len(qs) == 0:
        return True
    if step_deg <= 0.0:
        raise ValueError("step_deg must be positive")

    # The endpoints themselves may be in collision; check them before
    # subdividing.
    if not _configs_free_batch(qs, polygons):
        return False

    step = np.deg2rad(float(step_deg))
    for k in range(len(qs) - 1):
        dq = qs[k + 1] - qs[k]
        largest = float(np.max(np.abs(dq)))
        n = max(1, int(np.ceil(largest / step)))
        t = np.linspace(0.0, 1.0, n + 1)[:, None]
        samples = qs[k][None, :] + t * dq[None, :]
        if not _configs_free_batch(samples, polygons):
            return False
    return True


def cspace_occupancy(polygons, n: int = 360, margin: float = 0.0):
    """Occupancy mask of the configuration-space grid.

    The grid is ``n x n`` with cell centres

    ``theta[i] = -pi + (i + 0.5) * (2 * pi / n)``

    along both joint axes.  ``occupancy[i, j]`` is True when the configuration
    ``(theta[i], theta[j])`` is in collision.  The computation is vectorised;
    only the loop over obstacle edges remains in Python.
    """
    n = int(n)
    if n <= 0:
        raise ValueError("n must be a positive integer")
    if margin < 0.0:
        raise ValueError("margin must be non-negative")

    theta = -np.pi + (np.arange(n, dtype=float) + 0.5) * (2.0 * np.pi / n)
    q1, q2 = np.meshgrid(theta, theta, indexing="ij")

    elbow = np.stack([L1 * np.cos(q1), L1 * np.sin(q1)], axis=-1)
    tip = np.stack(
        [
            elbow[..., 0] + L2 * np.cos(q1 + q2),
            elbow[..., 1] + L2 * np.sin(q1 + q2),
        ],
        axis=-1,
    )
    base = np.zeros_like(elbow)

    occupancy = np.zeros((n, n), dtype=bool)
    for poly in polygons:
        poly = np.asarray(poly, dtype=float)
        if len(poly) < 3:
            continue
        occupancy |= _segments_hit_polygon(base, elbow, poly, margin)
        occupancy |= _segments_hit_polygon(elbow, tip, poly, margin)
    return occupancy



