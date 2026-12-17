import numpy as np

from .task import Task, polyline_free, polygons_for
from . import grid as grid_module, kinematics, reference

ENDPOINT_TOL = 0.09
GOAL_TOL = 0.05

RESAMPLE_COUNT = reference.RESAMPLE_COUNT


class Plan:
    def __init__(self, waypoints, success=None, cost=None, runtime_ms=None, solver='', meta=None):
        waypoints = np.asarray(waypoints, dtype=float)
        if waypoints.ndim != 2 or waypoints.shape[1] != 2 or len(waypoints) == 0:
            raise ValueError('Plan.waypoints must have shape (M, 2) with M >= 1')

        self.waypoints = waypoints
        self.success = success
        self.cost = cost
        self.runtime_ms = runtime_ms
        self.solver = solver
        self.meta = {} if meta is None else meta

    def __len__(self):
        return len(self.waypoints)


def _groups(plans):
    if isinstance(plans, Plan):
        return [[plans]]

    plans = list(plans)
    if not plans:
        return []
    if isinstance(plans[0], Plan):
        return [[p] for p in plans]

    return [list(group) for group in plans]


def _pairs(plans, tasks):
    task_list = [tasks] if isinstance(tasks, Task) else list(tasks)
    groups = _groups(plans)

    if len(task_list) == 1:
        return [(plan, task_list[0]) for group in groups for plan in group]

    if len(groups) != len(task_list):
        raise ValueError(
            f'{len(groups)} plan groups but {len(task_list)} tasks; pass one '
            'group per task, or a flat list plus a single task'
        )

    return [(plan, task) for group, task in zip(groups, task_list) for plan in group]


def _ik_candidates(p, exact):
    candidates = list(kinematics.ik(np.asarray(p, dtype=float)))
    candidates.append(np.asarray(exact, dtype=float).reshape(2))

    return candidates


def _endpoint_error(waypoint, p, exact):
    waypoint = np.asarray(waypoint, dtype=float)
    candidates = _ik_candidates(p, exact)
    if not candidates:
        return float('inf')

    errors = [np.linalg.norm(grid_module.wrap(waypoint - c)) for c in candidates]

    return float(min(errors))


def _score_one(plan, task):
    raw = np.asarray(plan.waypoints, dtype=float)
    polygons = polygons_for(task.layout)

    validity = bool(polyline_free(raw, polygons))
    endpoint_error = max(
        _endpoint_error(raw[0], task.p_start, task.q_start),
        _endpoint_error(raw[-1], task.p_goal, task.q_goal),
    )
    resampled = reference.resample(raw, RESAMPLE_COUNT)
    ratio = reference.polyline_length(resampled) / max(task.reference_length(), 1e-12)
    clearance = grid_module.min_clearance(task.grid, raw)

    _, tip = kinematics.fk(raw[-1])
    goal_error = float(np.linalg.norm(np.asarray(tip, dtype=float) - task.p_goal))

    success = bool(validity and endpoint_error <= ENDPOINT_TOL and goal_error <= GOAL_TOL)
    return {
        'validity': validity,
        'endpoint_error': float(endpoint_error),
        'optimality_ratio': float(ratio),
        'clearance': float(clearance),
        'success': success,
        'goal_error': goal_error,
        'runtime_ms': float('nan') if plan.runtime_ms is None else float(plan.runtime_ms),
        'solver': plan.solver,
        'claimed_success': plan.success,
        'claimed_cost': float('nan') if plan.cost is None else float(plan.cost),
    }


def _column(rows, key, dtype=float):
    return np.asarray([row[key] for row in rows], dtype=dtype)


def score_plans(plans, tasks):
    pairs = _pairs(plans, tasks)
    rows = [_score_one(plan, task) for plan, task in pairs]

    result = {
        'validity': _column(rows, 'validity', bool),
        'endpoint_error': _column(rows, 'endpoint_error'),
        'optimality_ratio': _column(rows, 'optimality_ratio'),
        'clearance': _column(rows, 'clearance'),
        'success': _column(rows, 'success', bool),
        'runtime_ms': _column(rows, 'runtime_ms'),
        'n_plans': len(rows),
        'solver': [row['solver'] for row in rows],
        'claimed_success': np.asarray(
            [row['claimed_success'] for row in rows], dtype=object
        ),
        'claimed_cost': _column(rows, 'claimed_cost'),
        'goal_error': _column(rows, 'goal_error'),
    }
    result['aggregate'] = _aggregate(result)

    return result


def _aggregate(result):
    if result['n_plans'] == 0:
        return {
            'n_plans': 0,
            'validity': float('nan'),
            'success': float('nan'),
            'optimality_ratio': float('nan'),
            'endpoint_error': float('nan'),
            'clearance': float('nan'),
            'runtime_ms_total': 0.0,
        }

    return {
        'n_plans': int(result['n_plans']),
        'validity': float(np.mean(result['validity'])),
        'success': float(np.mean(result['success'])),
        'optimality_ratio': float(np.mean(result['optimality_ratio'])),
        'endpoint_error': float(np.max(result['endpoint_error'])),
        'clearance': float(np.mean(result['clearance'])),
        'runtime_ms_total': float(np.nansum(result['runtime_ms'])),
    }
