"""Deterministic testbed for a planar two-link arm.

The package is intentionally small and free of side effects at import time.
Layouts are defined in :mod:`env.layouts`, kinematics in
:mod:`env.kinematics`, collision checking in :mod:`env.collision`, the
configuration-space grid and graph in :mod:`env.grid`, the planner-facing
planning surface (occupancy, distance field, graph) in :mod:`env.cspace`, the
task and scoring contracts in :mod:`env.task` and :mod:`env.scoring`, the
reference planner in :mod:`env.reference`, the dataset generator in
:mod:`env.dataset`, and the gymnasium environment (``ArmPlan-v0``) in
:mod:`env.env`.  The planner
adapters live in :mod:`env.planners`, the stand-in spaces in :mod:`env.spaces`.

The package is named ``env`` but is *not* a virtual environment: the scripts
inside it (``env/check_env.py``, ``env/check_env_api.py``, ``env/demo_random.py``) put the
repository root on ``sys.path`` when they are run directly, so
``python env/demo_random.py`` and ``python -m env.demo_random`` both work.
"""

__all__ = [
    "collision",
    "cspace",
    "dataset",
    "env",
    "grid",
    "kinematics",
    "layouts",
    "planners",
    "reference",
    "scoring",
    "spaces",
    "task",
]
