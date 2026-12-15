import numpy as np

from .kinematics import L1, L2, fk

_EPS = 1e-12


def _cross(u, v):
    return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]


def _point_segment_distance(points, a, b):
    points = np.asarray(points, dtype=float)
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    ab = b - a
    diff = points - a
    denom = ab[..., 0] ** 2 + ab[..., 1] ** 2
    safe = np.where(denom > 0.0, denom, 1.0)
    t = (diff[..., 0] * ab[..., 0] + diff[..., 1] * ab[..., 1]) / safe
    t = np.where(denom > 0.0, t, 0.0)
    t = np.clip(t, 0.0, 1.0)[..., None]

    projection = a + t * ab
    return np.linalg.norm(points - projection, axis=-1)


def _segment_segment_distance(a, b, c, d):
    return np.minimum.reduce(
        [
            _point_segment_distance(a, c, d),
            _point_segment_distance(b, c, d),
            _point_segment_distance(c, a, b),
            _point_segment_distance(d, a, b),
        ]
    )


def _segment_edge_hit(a, b, c, d):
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

    lo_x = np.maximum(np.minimum(a[..., 0], b[..., 0]), np.minimum(c[..., 0], d[..., 0]))
    hi_x = np.minimum(np.maximum(a[..., 0], b[..., 0]), np.maximum(c[..., 0], d[..., 0]))
    lo_y = np.maximum(np.minimum(a[..., 1], b[..., 1]), np.minimum(c[..., 1], d[..., 1]))
    hi_y = np.minimum(np.maximum(a[..., 1], b[..., 1]), np.maximum(c[..., 1], d[..., 1]))
    bbox = (lo_x <= hi_x + _EPS) & (lo_y <= hi_y + _EPS)

    straddle = (d1 * d2 <= _EPS) & (d3 * d4 <= _EPS)
    return bbox & straddle


def _points_in_polygon(points, poly):
    points = np.asarray(points, dtype=float)
    poly = np.asarray(poly, dtype=float)
    x = points[..., 0]
    y = points[..., 1]
    inside = np.zeros(points.shape[:-1], dtype=bool)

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


def _margin_hit(flat_a, flat_b, poly, margin):
    distance = np.full(flat_a.shape[0], np.inf)

    n = len(poly)
    for k in range(n):
        c = poly[k]
        d = poly[(k + 1) % n]
        distance = np.minimum(distance, _segment_segment_distance(flat_a, flat_b, c, d))

    return distance <= float(margin)


def _segments_hit_polygon(a, b, poly, margin=0.0):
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

    hit |= _points_in_polygon(flat_a, poly)
    hit |= _points_in_polygon(flat_b, poly)

    if margin > 0.0:
        hit |= _margin_hit(flat_a, flat_b, poly, margin)

    return hit.reshape(shape)


def segment_polygon_hit(a, b, poly, margin=0.0):
    a = np.asarray(a, dtype=float).reshape(-1)
    b = np.asarray(b, dtype=float).reshape(-1)
    poly = np.asarray(poly, dtype=float)

    if a.shape != (2,) or b.shape != (2,):
        raise ValueError('a and b must contain exactly two coordinates')
    if margin < 0.0:
        raise ValueError('margin must be non-negative')
    if len(poly) < 3:
        return False

    return bool(_segments_hit_polygon(a, b, poly, margin))


def _configs_free(qs, polygons, margin=0.0):
    qs = np.asarray(qs, dtype=float)
    if qs.ndim != 2 or qs.shape[1] != 2:
        raise ValueError('qs must have shape (N, 2)')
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


def config_free(q, polygons, margin=0.0):
    q = np.asarray(q, dtype=float).reshape(-1)
    if q.shape != (2,):
        raise ValueError('q must contain exactly two joint angles')
    if margin < 0.0:
        raise ValueError('margin must be non-negative')

    return _configs_free(q[None, :], polygons, margin)


def path_free(qs, polygons, step_deg=0.2):
    qs = np.asarray(qs, dtype=float)
    if qs.ndim != 2 or qs.shape[1] != 2:
        raise ValueError('qs must have shape (N, 2)')
    if len(qs) == 0:
        return True
    if step_deg <= 0.0:
        raise ValueError('step_deg must be positive')

    if not _configs_free(qs, polygons):
        return False

    step = np.deg2rad(float(step_deg))
    for k in range(len(qs) - 1):
        dq = qs[k + 1] - qs[k]
        dq = (dq + np.pi) % (2.0 * np.pi) - np.pi
        n = max(1, int(np.ceil(float(np.max(np.abs(dq))) / step)))
        t = np.linspace(0.0, 1.0, n + 1)[:, None]
        samples = qs[k][None, :] + t * dq[None, :]
        if not _configs_free(samples, polygons):
            return False

    return True


def _occupancy_links(q1, q2):
    elbow = np.stack([L1 * np.cos(q1), L1 * np.sin(q1)], axis=-1)
    tip = np.stack(
        [
            elbow[..., 0] + L2 * np.cos(q1 + q2),
            elbow[..., 1] + L2 * np.sin(q1 + q2),
        ],
        axis=-1,
    )
    return elbow, tip


def cspace_occupancy(polygons, n=360, margin=0.0):
    n = int(n)
    if n <= 0:
        raise ValueError('n must be a positive integer')
    if margin < 0.0:
        raise ValueError('margin must be non-negative')

    theta = -np.pi + (np.arange(n, dtype=float) + 0.5) * (2.0 * np.pi / n)
    q1, q2 = np.meshgrid(theta, theta, indexing='ij')

    elbow, tip = _occupancy_links(q1, q2)
    base = np.zeros_like(elbow)

    occupancy = np.zeros((n, n), dtype=bool)
    for poly in polygons:
        poly = np.asarray(poly, dtype=float)
        if len(poly) < 3:
            continue
        occupancy |= _segments_hit_polygon(base, elbow, poly, margin)
        occupancy |= _segments_hit_polygon(elbow, tip, poly, margin)

    return occupancy
