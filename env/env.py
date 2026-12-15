import numpy as np

from . import cspace as cspace_module, dataset, grid as grid_module, kinematics, layouts, spaces, task as task_module

try:
    import gymnasium as gym

    BaseEnv = gym.Env
except ImportError:
    gym = None

    class BaseEnv:
        metadata = {'render_modes': []}
        render_mode = None
        spec = None

        def __init__(self):
            self.np_random = np.random.default_rng()

        @property
        def unwrapped(self):
            return self

        def reset(self, *, seed=None, options=None):
            if seed is not None:
                self.np_random = np.random.default_rng(seed)

            return None, {}

        def close(self):
            pass


_POSITION_SCALE = 2.5


def _make_axes():
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(4.0, 4.0), dpi=100)
    canvas = FigureCanvasAgg(figure)
    axes = figure.add_subplot(111)
    axes.set_aspect('equal')
    axes.set_xlim(-2.2, 2.2)
    axes.set_ylim(-2.2, 2.2)
    axes.grid(True, linewidth=0.3, alpha=0.4)

    return figure, canvas, axes


def _draw_obstacles(axes, name):
    from matplotlib.patches import Polygon as MplPolygon

    for poly in task_module.polygons_for(name):
        axes.add_patch(
            MplPolygon(
                np.asarray(poly, dtype=float),
                closed=True,
                facecolor='#c9c9c9',
                edgecolor='#666666',
                linewidth=0.8,
                zorder=1,
            )
        )


def _draw_robot(axes, trace, q):
    trace = np.asarray(trace, dtype=float)
    _, tips = kinematics.fk(trace)
    axes.plot(
        tips[:, 0], tips[:, 1], color='#1f77b4', linewidth=1.0, alpha=0.6, zorder=2
    )

    points = kinematics.arm_points(q)
    axes.plot(
        points[:, 0],
        points[:, 1],
        '-o',
        color='#d62728',
        linewidth=3.0,
        markersize=4.0,
        zorder=3,
    )


class ArmPlanEnv(BaseEnv):
    metadata = {'render_modes': ['rgb_array'], 'render_fps': 10}

    def __init__(
        self,
        layout='elbowflip',
        split='test',
        render_mode=None,
        dt=0.05,
        max_qdot=3.14159,
        max_episode_steps=200,
        seed=0,
        n_obstacles=4,
    ):
        super().__init__()
        if render_mode not in (None, 'rgb_array'):
            raise ValueError("render_mode must be None or 'rgb_array'")
        if dt <= 0.0:
            raise ValueError('dt must be positive')
        if max_qdot <= 0.0:
            raise ValueError('max_qdot must be positive')
        if max_episode_steps <= 0:
            raise ValueError('max_episode_steps must be positive')

        self.layout_name = str(layout)
        self.split = str(split)
        self.render_mode = render_mode
        self.dt = float(dt)
        self.max_qdot = float(max_qdot)
        self.max_episode_steps = int(max_episode_steps)

        query_seed = 0 if seed is None else int(seed)
        if self.layout_name == 'random':
            self.layout_name = layouts.random_layout(query_seed, n_obstacles)

        self.queries = dataset.make_queries(self.layout_name, split=self.split, seed=query_seed)

        self.observation_space = spaces.Box(-1.0, 1.0, (4,), dtype=np.float32, seed=seed)
        self.action_space = spaces.Box(-1.0, 1.0, (2,), dtype=np.float32, seed=seed)

        super().reset(seed=seed)

        self._task = None
        self._q = np.zeros(2)
        self._steps = 0
        self._trace = []
        self._d_prev = float('inf')
        self._index = -1

    @property
    def task(self):
        if self._task is None:
            raise RuntimeError('call reset() before reading env.task')

        return self._task

    @property
    def cspace(self):
        return task_module.cspace_for(self.layout_name)

    @property
    def state(self):
        return self._q.copy()

    @property
    def cell(self):
        return cspace_module.config_to_index(self._q, self.cspace.n)

    def reference_length(self, k):
        return float(self.queries[int(k)].reference_length())

    def seed(self, seed=None):
        super().reset(seed=seed)
        if seed is not None:
            self.action_space.seed(seed)
            self.observation_space.seed(seed)

        return [seed]

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.action_space.seed(seed)
            self.observation_space.seed(seed)

        options = {} if options is None else dict(options)
        if 'task' in options:
            task = options['task']
            index = int(task.query_id)
        else:
            if 'query_id' in options:
                index = int(options['query_id'])
            else:
                index = int(self.np_random.integers(0, len(self.queries)))

            task = self.queries[index]
            if 'q_start' in options:
                task = task.with_start(options['q_start'])

        self._index = index
        self._task = task
        self._q = np.asarray(task.q_start, dtype=float).copy()
        self._steps = 0
        self._trace = [self._q.copy()]
        self._d_prev = self._tip_distance(self._q)

        info = {
            'task': task,
            'start': cspace_module.config_to_index(task.q_start, self.cspace.n),
            'goal': cspace_module.config_to_index(task.q_goal, self.cspace.n),
            'reference_length': float(task.reference_length()),
            'query_id': index,
        }
        return self._observation(), info

    def step(self, action):
        if self._task is None:
            raise RuntimeError('call reset() before step()')

        action = np.clip(np.asarray(action, dtype=float).reshape(2), -1.0, 1.0)
        q_prev = self._q
        q_new = q_prev + action * self.max_qdot * self.dt

        collision = not self._task.is_motion_valid(q_prev, q_new)
        self._steps += 1

        if collision:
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

        self._q = np.asarray(grid_module.wrap(q), dtype=float).copy()
        self._trace.append(self._q.copy())
        truncated = bool(not terminated and self._steps >= self.max_episode_steps)

        _, tip = kinematics.fk(self._q)
        info = {
            'collision': bool(collision),
            'success': bool(success),
            'q': self._q.copy(),
            'ee': np.asarray(tip, dtype=float).copy(),
            'distance': float(distance),
            'steps': self._steps,
        }
        return self._observation(), float(reward), bool(terminated), truncated, info

    def _tip_distance(self, q):
        _, tip = kinematics.fk(np.asarray(q, dtype=float).reshape(2))

        return float(np.linalg.norm(tip - self._task.p_goal))

    def _observation(self):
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

    def sample_batch(self, count, rng=None):
        grid = task_module.grid_for(self.layout_name)
        generator = self.np_random if rng is None else rng
        return grid_module.sample_free(grid, int(count), generator)

    def close(self):
        pass

    def render(self):
        if self.render_mode is None:
            return None
        if self._task is None:
            raise RuntimeError('call reset() before render()')

        figure, canvas, axes = _make_axes()
        _draw_obstacles(axes, self.layout_name)
        _draw_robot(axes, self._trace, self._q)

        goal = np.asarray(self._task.p_goal, dtype=float)
        axes.plot(goal[0], goal[1], marker='*', markersize=14, color='#2ca02c', zorder=4)
        start = np.asarray(self._task.p_start, dtype=float)
        axes.plot(start[0], start[1], marker='o', markersize=5, color='k', zorder=4)
        axes.set_title(
            f'{self.layout_name} / query {self._index} / cell {self.cell} / step {self._steps}',
            fontsize=8,
        )

        canvas.draw()
        rgb = np.asarray(canvas.buffer_rgba())[:, :, :3]
        return np.ascontiguousarray(rgb, dtype=np.uint8)


if gym is not None:
    if 'ArmPlan-v0' not in gym.registry:
        gym.register(
            id='ArmPlan-v0',
            entry_point='env.env:ArmPlanEnv',
            max_episode_steps=None,
        )
