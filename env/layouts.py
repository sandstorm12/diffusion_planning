"""Static obstacle layouts for the two-link arm testbed.

Each layout is a list of simple, counter-clockwise polygons.  Polygons are
stored as float arrays of shape ``(K, 2)``.

Every rectangle below is specified by ``(x_min, y_min, x_max, y_max)``.  The
arm base sits at the origin and is part of the kinematic chain, so no obstacle
may contain the base; :func:`get_layout` asserts this whenever a layout is
loaded.  (The raw :data:`LAYOUTS` table is kept verbatim for reference.)
"""

from __future__ import annotations

import numpy as np

__all__ = ["LAYOUTS", "get_layout", "polygon_area", "validate_polygons"]


def _rect(x_min: float, y_min: float, x_max: float, y_max: float):
    """Return the four corners of an axis-aligned rectangle, CCW."""
    return [
        (x_min, y_min),
        (x_max, y_min),
        (x_max, y_max),
        (x_min, y_max),
    ]


#: The five layouts, transcribed verbatim from §4 of the task, where every
#: polygon is the rectangle ``(x_min, y_min, x_max, y_max)``.  ``open``
#: intentionally has no obstacles.
#:
#: NOTE: the ``slot`` layout as specified places its lower bar over the arm
#: base at the origin -- ``(-0.05, -1.60, 0.05, 0.25)`` contains ``(0, 0)`` --
#: which §3.2/§4 forbid.  The numbers are kept unchanged because the task
#: forbids editing a layout to make a test pass; :func:`get_layout` therefore
#: raises for ``slot`` and the conflict is reported by ``env/check_env.py``.
LAYOUTS: dict[str, list[list[tuple[float, float]]]] = {
    "open": [],
    "elbowflip": [
        _rect(-0.05, 0.60, 0.05, 1.40),
    ],
    "slot": [
        _rect(-0.05, -1.60, 0.05, 0.25),
        _rect(-0.05, 0.55, 0.05, 1.60),
    ],
    "cluttered": [
        _rect(0.60, 0.80, 0.95, 1.15),
        _rect(-1.10, 0.55, -0.75, 0.90),
        _rect(0.70, -1.20, 1.05, -0.85),
        _rect(-0.90, -1.05, -0.55, -0.70),
        _rect(1.30, 0.05, 1.55, 0.30),
    ],
    "fold": [
        _rect(0.50, -0.10, 1.80, 0.10),
    ],
}


def polygon_area(poly) -> float:
    """Signed area of a polygon (positive when counter-clockwise)."""
    poly = np.asarray(poly, dtype=float)
    x = poly[:, 0]
    y = poly[:, 1]
    return float(0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _point_on_segment(point, a, b, tol: float = 1e-12) -> bool:
    """True if ``point`` lies on the closed segment ``a``--``b``."""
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


def _point_in_polygon(point, poly) -> bool:
    """Closed point-in-polygon test (boundary counts as inside)."""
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


def validate_polygons(polygons, name: str = "<layout>"):
    """Validate a layout and return it unchanged.

    Raises
    ------
    ValueError
        If a polygon has fewer than three vertices, is not counter-clockwise,
        or contains the arm base at the origin.
    """
    for index, poly in enumerate(polygons):
        poly = np.asarray(poly, dtype=float)
        if poly.ndim != 2 or poly.shape[1] != 2 or len(poly) < 3:
            raise ValueError(
                f"{name}: polygon {index} must have shape (K, 2), K >= 3"
            )
        if not np.all(np.isfinite(poly)):
            raise ValueError(f"{name}: polygon {index} has non-finite vertices")
        area = polygon_area(poly)
        if area <= 0.0:
            raise ValueError(
                f"{name}: polygon {index} is not counter-clockwise "
                f"(signed area {area:.6g})"
            )
        if _point_in_polygon(np.zeros(2), poly):
            raise ValueError(
                f"{name}: polygon {index} contains the arm base at the "
                "origin; this is a layout error"
            )
    return polygons


def get_layout(name: str):
    """Return a validated, independent copy of the named layout.

    The polygons are returned as ``np.ndarray`` objects of shape ``(K, 2)``.
    An unknown name raises :class:`KeyError`; an invalid layout raises
    :class:`ValueError` from :func:`validate_polygons`.
    """
    if name not in LAYOUTS:
        raise KeyError(f"unknown layout {name!r}; choose from {sorted(LAYOUTS)}")
    polygons = [np.array(poly, dtype=float, copy=True) for poly in LAYOUTS[name]]
    validate_polygons(polygons, name=name)
    return polygons
