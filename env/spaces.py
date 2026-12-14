"""Gymnasium spaces, with a dependency-free fallback.

``gymnasium`` is optional.  When it is installed this module simply re-exports
``gymnasium.spaces.Box`` and ``gymnasium.spaces.Discrete``, which is the path
the ``diffplan`` environment takes.  When it is not, two small stand-ins are
defined instead; they implement the surface :mod:`env.env` and the acceptance
tests use (``shape``, ``dtype``, ``low``, ``high``, ``np_random``, ``sample()``,
``seed()``, ``contains()``) with gymnasium's semantics -- float32 boxes, and
``seed(seed)`` returning ``[seed]`` and reseeding ``np_random`` -- so the
environment behaves the same in a NumPy-only installation.

``HAVE_GYMNASIUM`` records which of the two happened.
"""

from __future__ import annotations

import numpy as np

__all__ = ["HAVE_GYMNASIUM", "Box", "Discrete", "gym"]

try:  # pragma: no cover - exercised by whichever branch is installed
    import gymnasium as gym
    from gymnasium.spaces import Box, Discrete

    HAVE_GYMNASIUM = True
except ImportError:  # pragma: no cover - the fallback path
    gym = None
    HAVE_GYMNASIUM = False

    class Box:
        """Minimal stand-in for :class:`gymnasium.spaces.Box`.

        Sampling is uniform over the box, drawn from :attr:`np_random` exactly
        as gymnasium's ``Box`` does.  The dtype defaults to ``float32`` for the
        same reason: it is gymnasium's ``Box`` default, and :meth:`contains`
        compares the dtype of its argument against it.
        """

        def __init__(self, low, high, shape=None, dtype=np.float32, seed=None):
            self.dtype = np.dtype(dtype)
            if shape is None:
                self.low = np.asarray(low, dtype=self.dtype)
                self.high = np.asarray(high, dtype=self.dtype)
                self.shape = self.low.shape
            else:
                self.shape = tuple(int(s) for s in shape)
                self.low = np.full(self.shape, low, dtype=self.dtype)
                self.high = np.full(self.shape, high, dtype=self.dtype)
            self._np_random = None
            self.seed(seed)

        @property
        def np_random(self):
            """The generator :meth:`sample` draws from (seeded lazily)."""
            if self._np_random is None:
                self._np_random = np.random.default_rng()
            return self._np_random

        @property
        def is_bounded(self) -> bool:
            """True when both bounds are finite."""
            return bool(np.all(np.isfinite(self.low)) and np.all(np.isfinite(self.high)))

        def seed(self, seed=None):
            """Seed the internal generator used by :meth:`sample`."""
            self._np_random = np.random.default_rng(seed)
            return [seed]

        def sample(self):
            """Return one uniformly random point inside the box."""
            out = self.np_random.uniform(self.low, self.high)
            return np.asarray(out, dtype=self.dtype).reshape(self.shape)

        def contains(self, x) -> bool:
            """True when ``x`` has the right dtype and shape and is inside."""
            x = np.asarray(x)
            return (
                bool(np.can_cast(x.dtype, self.dtype))
                and x.shape == self.shape
                and bool(np.all(x >= self.low))
                and bool(np.all(x <= self.high))
            )

        def __contains__(self, x) -> bool:
            return self.contains(x)

        def __repr__(self) -> str:
            return f"Box({self.low}, {self.high}, {self.shape}, {self.dtype})"

    class Discrete:
        """Minimal stand-in for :class:`gymnasium.spaces.Discrete`."""

        def __init__(self, n, seed=None):
            self.n = int(n)
            self.shape = ()
            self.dtype = np.dtype(np.int64)
            self.start = 0
            self._np_random = None
            self.seed(seed)

        @property
        def np_random(self):
            """The generator :meth:`sample` draws from (seeded lazily)."""
            if self._np_random is None:
                self._np_random = np.random.default_rng()
            return self._np_random

        def seed(self, seed=None):
            """Seed the internal generator used by :meth:`sample`."""
            self._np_random = np.random.default_rng(seed)
            return [seed]

        def sample(self):
            """Return one uniformly random integer in ``[0, n)``."""
            return int(self.np_random.integers(self.n))

        def contains(self, x) -> bool:
            """True when ``x`` is an integer in ``[0, n)``."""
            try:
                value = int(x)
            except (TypeError, ValueError):
                return False
            return value == x and 0 <= value < self.n

        def __contains__(self, x) -> bool:
            return self.contains(x)

        def __repr__(self) -> str:
            return f"Discrete({self.n})"
