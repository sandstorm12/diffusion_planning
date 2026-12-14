import numpy as np

try:
    import gymnasium as gym
    from gymnasium.spaces import Box, Discrete

    HAVE_GYMNASIUM = True
except ImportError:
    gym = None
    HAVE_GYMNASIUM = False

    class Box:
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
            if self._np_random is None:
                self._np_random = np.random.default_rng()

            return self._np_random

        @property
        def is_bounded(self):
            return bool(np.all(np.isfinite(self.low)) and np.all(np.isfinite(self.high)))

        def seed(self, seed=None):
            self._np_random = np.random.default_rng(seed)
            return [seed]

        def sample(self):
            out = self.np_random.uniform(self.low, self.high)
            return np.asarray(out, dtype=self.dtype).reshape(self.shape)

        def contains(self, x):
            x = np.asarray(x)

            return (
                bool(np.can_cast(x.dtype, self.dtype))
                and x.shape == self.shape
                and bool(np.all(x >= self.low))
                and bool(np.all(x <= self.high))
            )

        def __contains__(self, x):
            return self.contains(x)

        def __repr__(self):
            return f'Box({self.low}, {self.high}, {self.shape}, {self.dtype})'

    class Discrete:
        def __init__(self, n, seed=None):
            self.n = int(n)
            self.shape = ()
            self.dtype = np.dtype(np.int64)
            self.start = 0
            self._np_random = None
            self.seed(seed)

        @property
        def np_random(self):
            if self._np_random is None:
                self._np_random = np.random.default_rng()

            return self._np_random

        def seed(self, seed=None):
            self._np_random = np.random.default_rng(seed)
            return [seed]

        def sample(self):
            return int(self.np_random.integers(self.n))

        def contains(self, x):
            try:
                value = int(x)
            except (TypeError, ValueError):
                return False

            return value == x and 0 <= value < self.n

        def __contains__(self, x):
            return self.contains(x)

        def __repr__(self):
            return f'Discrete({self.n})'
