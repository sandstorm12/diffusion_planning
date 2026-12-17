import numpy as np

MIN_SIDE = 0.15
MAX_SIDE = 0.45
MIN_RADIUS = 0.6
MAX_RADIUS = 1.7


def _rect(x_min, y_min, x_max, y_max):
    return [
        (x_min, y_min),
        (x_max, y_min),
        (x_max, y_max),
        (x_min, y_max),
    ]


LAYOUTS = {
    'open': [],
    'elbowflip': [
        _rect(-0.05, 0.60, 0.05, 1.40),
    ],
    'slot': [
        _rect(-0.05, -1.60, 0.05, 0.25),
        _rect(-0.05, 0.55, 0.05, 1.60),
    ],
    'cluttered': [
        _rect(0.60, 0.80, 0.95, 1.15),
        _rect(-1.10, 0.55, -0.75, 0.90),
        _rect(0.70, -1.20, 1.05, -0.85),
        _rect(-0.90, -1.05, -0.55, -0.70),
        _rect(1.30, 0.05, 1.55, 0.30),
    ],
    'fold': [
        _rect(0.50, -0.10, 1.80, 0.10),
    ],
}


def polygon_area(poly):
    poly = np.asarray(poly, dtype=float)
    x = poly[:, 0]
    y = poly[:, 1]
    return float(0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _point_on_segment(point, a, b, tol=1e-12):
    point = np.asarray(point, dtype=float)
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    ab = b - a
    ap = point - a
    cross = ab[0] * ap[1] - ab[1] * ap[0]
    if abs(cross) > tol:
        return False

    dot = float(np.dot(ap, ab))
    if dot < -tol:
        return False

    return dot <= float(np.dot(ab, ab)) + tol


def _point_in_polygon(point, poly):
    point = np.asarray(point, dtype=float)
    poly = np.asarray(poly, dtype=float)
    x, y = point

    inside = False
    n = len(poly)
    for k in range(n):
        a = poly[k]
        b = poly[(k + 1) % n]
        if _point_on_segment(point, a, b):
            return True
        if (a[1] > y) != (b[1] > y):
            x_cross = a[0] + (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1])
            if x < x_cross:
                inside = not inside

    return inside


def validate_polygons(polygons, name='<layout>'):
    for index, poly in enumerate(polygons):
        poly = np.asarray(poly, dtype=float)
        if poly.ndim != 2 or poly.shape[1] != 2 or len(poly) < 3:
            raise ValueError(f'{name}: polygon {index} must have shape (K, 2), K >= 3')
        if not np.all(np.isfinite(poly)):
            raise ValueError(f'{name}: polygon {index} has non-finite vertices')

        area = polygon_area(poly)
        if area <= 0.0:
            raise ValueError(
                f'{name}: polygon {index} is not counter-clockwise '
                f'(signed area {area:.6g})'
            )

        if _point_in_polygon(np.zeros(2), poly):
            raise ValueError(
                f'{name}: polygon {index} contains the arm base at the '
                'origin; this is a layout error'
            )

    return polygons


def get_layout(name):
    if name not in LAYOUTS:
        raise KeyError(f'unknown layout {name!r}; choose from {sorted(LAYOUTS)}')

    polygons = [np.array(poly, dtype=float, copy=True) for poly in LAYOUTS[name]]
    return validate_polygons(polygons, name=name)


def _random_rect(rng):
    w, h = rng.uniform(MIN_SIDE, MAX_SIDE, 2)
    while True:
        radius = rng.uniform(MIN_RADIUS, MAX_RADIUS)
        angle = rng.uniform(0.0, 2.0 * np.pi)
        cx, cy = radius * np.cos(angle), radius * np.sin(angle)
        if abs(cx) < w / 2 and abs(cy) < h / 2:
            continue

        return _rect(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def random_layout(seed, count=4):
    rng = np.random.default_rng(seed)
    name = f'random{int(seed)}_{int(count)}'
    LAYOUTS[name] = [_random_rect(rng) for _ in range(int(count))]

    return name
