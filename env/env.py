"""Gymnasium environment for planning with the planar two-link arm.

The environment executes a plan in closed loop: an action is a pair of joint
velocities, the state is the joint configuration, and every executed step is
validated with the same segment test the planners use
(:meth:`env.task.Task.is_motion_valid`), so planning and execution can never
disagree about what a collision is.

There is no map in the observation.  The layout is fixed per environment and
lives in ``env.task`` (and in ``env.queries``); a policy that needs geometry
should read it from there, which keeps the observation space independent of
the layout.  The layout-level planning surface -- occupancy mask, distance
field and 8-connected graph -- is reached through :attr:`ArmPlanEnv.cspace`
and is deliberately never copied into the observation or into ``info``.

The class is a real :class:`gymnasium.Env`: it seeds through
``super().reset(seed=...)`` and :attr:`np_random`, declares float32 ``Box``
spaces, is registered as ``ArmPlan-v0``, and passes
``gymnasium.utils.env_checker.check_env`` (see ``env/check_env_api.py``).  When
gymnasium is not installed, :class:`BaseEnv` below provides the small subset of
the base class the environment and the acceptance tests use, so a NumPy-only
installation still runs.
"""

from __future__ import annotations

import numpy as np

from . import (
    cspace as cspace_module,
    dataset,
    grid as grid_module,
    kinematics,
    spaces,
    task as task_module,
)

try:  # pragma: no cover - depends on the installation
    import gymnasium as gym

    BaseEnv = gym.Env
except ImportError:  # pragma: no cover - the fallback path
    gym = None

    class BaseEnv:
        """Stand-in for :class:`gymnasium.Env` in a NumPy-only installation.

        It provides the pieces of ``gymnasium.Env`` that :class:`ArmPlanEnv`
        and the acceptance tests rely on -- ``unwrapped``, ``np_random`` and
        ``reset(seed=...)`` -- so the environment always calls
        ``super().reset(seed=seed)``, exactly as gymnasium prescribes.
        """

        metadata = {"render_modes": []}
        render_mode = None
        spec = None

        def __init__(self):
            self.np_random = np.random.default_rng()

        @property
        def unwrapped(self):
            """The environment itself (no wrappers are used)."""
            return self

        def reset(self, *, seed=None, options=None):
            """Seed the generator when a seed is given (gymnasium semantics)."""
            if seed is not None:
                self.np_random = np.random.default_rng(seed)
            return None, {}

        def close(self):
            """Nothing to release."""


__all__ = ["ArmPlanEnv", "BaseEnv"]

#: Workspace extent used to normalise the goal position in the observation.
_POSITION_SCALE = 2.5


class ArmPlanEnv(BaseEnv):
    """Plan-and-execute environment for one obstacle layout.

    Parameters
    ----------
    layout : str
        Layout name; must be a key of :data:`env.layouts.LAYOUTS`.
    split : str
        Query split, one of ``"train"``, ``"val"``, ``"test"``.
    render_mode : str or None
        ``None`` or ``"rgb_array"``.
    dt : float
        Integration step in seconds.
    max_qdot : float
        Joint speed at ``|action| = 1``, in rad/s.
    max_episode_steps : int
        Episode length in steps.
    seed : int or None
        Seed of the query set and of the episode RNG.  This is the one
        parameter that is not part of the original constructor contract: it
        exists so that two constructions with the same seed are identical,
        which is what the determinism test needs.  ``None`` leaves the episode
        RNG to gymnasium's entropy seeding.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 10}

    def __init__(
        self,
        layout: str = "elbowflip",
        split: str = "test",
        render_mode: str | None = None,
        dt: float = 0.05,
        max_qdot: float = 3.14159,
        max_episode_steps: int = 200,
        seed: int | None = 0,
    ):
        super().__init__()
        if render_mode not in (None, "rgb_array"):
            raise ValueError("render_mode must be None or 'rgb_array'")
        if dt <= 0.0:
            raise ValueError("dt must be positive")
        if max_qdot <= 0.0:
            raise ValueError("max_qdot must be positive")
        if max_episode_steps <= 0:
            raise ValueError("max_episode_steps must be positive")

        self.layout_name = str(layout)
        self.split = str(split)
        self.render_mode = render_mode
        self.dt = float(dt)
        self.max_qdot = float(max_qdot)
        self.max_episode_steps = int(max_episode_steps)

        query_seed = 0 if seed is None else int(seed)
        self.queries = dataset.make_queries(
            self.layout_name, split=self.split, seed=query_seed
        )

        # Gymnasium convention: Box spaces hold float32 and observations come
        # back in the dtype of their space (see :meth:`_observation`).
        self.observation_space = spaces.Box(
            -1.0, 1.0, (4,), dtype=np.float32, seed=seed
        )
        self.action_space = spaces.Box(-1.0, 1.0, (2,), dtype=np.float32, seed=seed)

        # Seed gymnasium's own generator (``env.np_random``) from the
        # constructor seed, so two constructions with the same seed are
        # identical from the first episode on.  In a NumPy-only installation
        # the same call seeds the stand-in generator.
        super().reset(seed=seed)

        self._task = None
        self._q = np.zeros(2)
        self._steps = 0
        self._trace: list[np.ndarray] = []
        self._d_prev = float("inf")
        self._index = -1

    # -- spaces -----------------------------------------------------------
    @property
    def task(self) -> task_module.Task:
        """The task of the current episode."""
        if self._task is None:
            raise RuntimeError("call reset() before reading env.task")
        return self._task

    @property
    def cspace(self) -> cspace_module.Cspace:
        """The layout-level planning surface shared by A*, RRT* and diffusion.

        Built once per layout on first access and cached in the layout
        context, so reading it never rebuilds the occupancy mask, the distance
        field or the graph; repeated reads return the same object.
        """
        return task_module.cspace_for(self.layout_name)

    @property
    def state(self) -> np.ndarray:
        """The current joint configuration, shape ``(2,)``."""
        return self._q.copy()

    def reference_length(self, k: int) -> float:
        """Reference path length of query ``k``, in radians."""
        return float(self.queries[int(k)].reference_length())

    def seed(self, seed=None):
        """Seed the episode RNG and both spaces; returns ``[seed]``.

        ``reset(seed=...)`` is the gymnasium spelling of the same operation and
        is what ``gymnasium.utils.env_checker`` prescribes; this method is kept
        because the interface contract lists ``env.seed``.  gymnasium has
        dropped official support for ``Env.seed``, so ``check_env`` reports it
        as a deprecation warning and ``env/check_env_api.py`` treats exactly that
        warning as expected.
        """
        super().reset(seed=seed)
        if seed is not None:
            self.action_space.seed(seed)
            self.observation_space.seed(seed)
        return [seed]

    # -- episode ----------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        """Start a new episode and return ``(observation, info)``.

        ``seed`` reseeds :attr:`np_random` (through ``super().reset``) and both
        spaces; without it the episode is drawn from the current generator,
        which is what gymnasium requires.
        """
        super().reset(seed=seed)
        if seed is not None:
            self.action_space.seed(seed)
            self.observation_space.seed(seed)
        options = {} if options is None else dict(options)

        if "query_id" in options:
            index = int(options["query_id"])
        else:
            index = int(self.np_random.integers(0, len(self.queries)))
        task = self.queries[index]
        if "q_start" in options:
            task = task.with_start(options["q_start"])

        self._index = index
        self._task = task
        self._q = np.asarray(task.q_start, dtype=float).copy()
        self._steps = 0
        self._trace = [self._q.copy()]
        self._d_prev = self._tip_distance(self._q)

        info = {
            "task": task,
            "reference_length": float(task.reference_length()),
            "query_id": index,
        }
        return self._observation(), info

    def step(self, action):
        """Execute one joint-velocity action; returns the 5-tuple."""
        if self._task is None:
            raise RuntimeError("call reset() before step()")
        action = np.clip(np.asarray(action, dtype=float).reshape(2), -1.0, 1.0)

        low, high = self._task.bounds
        q_prev = self._q
        q_new = np.clip(q_prev + action * self.max_qdot * self.dt, low, high)

        collision = not self._task.is_motion_valid(q_prev, q_new)
        self._steps += 1

        if collision:
            # The arm stops at the last valid configuration, so it never
            # enters an obstacle, not even for a single frame.
            q = q_prev
            reward = -10.0
            terminated = True
            success = False
            distance = self._d_prev
        else:
            q = q_new
            distance = self._tip_distance(q)
            reward = 5.0 * (self._d_prev - distance) - 0.01
            self._d_prev = distance
            success = self._task.goal_test(q)
            terminated = bool(success)
            if success:
                reward = 10.0

        self._q = np.asarray(q, dtype=float).copy()
        self._trace.append(self._q.copy())
        truncated = bool(not terminated and self._steps >= self.max_episode_steps)

        _, tip = kinematics.fk(self._q)
        info = {
            "collision": bool(collision),
            "success": bool(success),
            "q": self._q.copy(),
            "ee": np.asarray(tip, dtype=float).copy(),
            "distance": float(distance),
            "steps": self._steps,
        }
        return self._observation(), float(reward), bool(terminated), truncated, info

    # -- helpers ----------------------------------------------------------
    def _tip_distance(self, q) -> float:
        """Distance between the end effector at ``q`` and ``p_goal``."""
        _, tip = kinematics.fk(np.asarray(q, dtype=float).reshape(2))
        return float(np.linalg.norm(tip - self._task.p_goal))

    def _observation(self) -> np.ndarray:
        """``[q1/pi, q2/pi, p_goal_x/2.5, p_goal_y/2.5]``."""
        q = np.asarray(self._q, dtype=float)
        goal = np.asarray(self._task.p_goal, dtype=float)
        obs = np.array(
            [
                q[0] / np.pi,
                q[1] / np.pi,
                goal[0] / _POSITION_SCALE,
                goal[1] / _POSITION_SCALE,
            ]
        )
        return np.clip(obs, -1.0, 1.0).astype(np.float32, copy=False)

    def sample_batch(self, count: int, rng=None) -> np.ndarray:
        """``count`` random free configurations of this layout."""
        grid = task_module.grid_for(self.layout_name)
        generator = self.np_random if rng is None else rng
        return grid_module.sample_free(grid, int(count), generator)

    def close(self) -> None:
        """Nothing to release: rendering uses a temporary figure."""

    # -- rendering --------------------------------------------------------
    def render(self):
        """Draw the workspace state and return an ``(H, W, 3)`` uint8 array.

        Returns ``None`` when ``render_mode`` is ``None``.  The figure is built
        through the Agg canvas directly, so rendering never touches the global
        matplotlib backend and works head-less.
        """
        if self.render_mode is None:
            return None
        if self._task is None:
            raise RuntimeError("call reset() before render()")

        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        from matplotlib.patches import Polygon as MplPolygon

        figure = Figure(figsize=(4.0, 4.0), dpi=100)
        canvas = FigureCanvasAgg(figure)
        axes = figure.add_subplot(111)
        axes.set_aspect("equal")
        axes.set_xlim(-2.2, 2.2)
        axes.set_ylim(-2.2, 2.2)
        axes.grid(True, linewidth=0.3, alpha=0.4)

        for poly in task_module.polygons_for(self.layout_name):
            axes.add_patch(
                MplPolygon(
                    np.asarray(poly, dtype=float),
                    closed=True,
                    facecolor="#c9c9c9",
                    edgecolor="#666666",
                    linewidth=0.8,
                    zorder=1,
                )
            )

        trace = np.asarray(self._trace, dtype=float)
        _, tips = kinematics.fk(trace)
        axes.plot(
            tips[:, 0], tips[:, 1], color="#1f77b4", linewidth=1.0, alpha=0.6, zorder=2
        )

        points = kinematics.arm_points(self._q)
        axes.plot(
            points[:, 0],
            points[:, 1],
            "-o",
            color="#d62728",
            linewidth=3.0,
            markersize=4.0,
            zorder=3,
        )

        goal = np.asarray(self._task.p_goal, dtype=float)
        axes.plot(goal[0], goal[1], marker="*", markersize=14, color="#2ca02c", zorder=4)
        start = np.asarray(self._task.p_start, dtype=float)
        axes.plot(start[0], start[1], marker="o", markersize=5, color="k", zorder=4)
        axes.set_title(
            f"{self.layout_name} / query {self._index} / step {self._steps}", fontsize=8
        )

        canvas.draw()
        rgb = np.asarray(canvas.buffer_rgba())[:, :, :3]
        return np.ascontiguousarray(rgb, dtype=np.uint8)


if gym is not None:  # pragma: no cover - depends on the installation
    if "ArmPlan-v0" not in gym.registry:
        # ``max_episode_steps=None``: the environment truncates itself at its
        # own ``max_episode_steps``, so gymnasium must not add a second
        # TimeLimit wrapper on top.
        gym.register(
            id="ArmPlan-v0",
            entry_point="env.env:ArmPlanEnv",
            max_episode_steps=None,
        )
