# Diffusion planning for a two-link arm

Motion planning for a planar two-link arm in its 2-D joint space: a 360x360
configuration-space grid, A* and RRT* baselines, and a trajectory diffusion
model trained on A* paths.

## Environment

All scripts run in the `diffplan` conda environment (Python 3.10, torch with
CUDA, numpy, scipy, matplotlib, Pillow, tqdm, lmdb). gymnasium is optional;
when installed the environment registers as `ArmPlan-v0`.

## Pipeline

```
python a_star.py          # A* on a random layout -> a_star.gif
python rrt_star.py        # RRT* on a custom layout -> rrt_star.gif
python sample_dataset.py  # A* paths, 1000 random layouts -> dataset/astar.lmdb
python train.py           # train on the LMDB -> cache/diffusion_planner.pt
python eval.py            # layouts 900-999, five planners compared
python demo.py            # one task; PLANNER picks astar, rrt_star or diffusion
```

## Method

Cosine-schedule DDPM with 100 steps over 32-waypoint joint trajectories. The
denoiser is a stride-2 1-D conv encoder/decoder with skip connections,
GELU and GroupNorm; time, start/goal and the occupancy map (a small CNN) are
summed into one embedding and injected through FiLM at every layer. At
planning time eight samples are drawn, the shortest collision-free one is
kept, and the straight start-goal line is the fallback. Endpoints are clamped
to the lifted start/goal at every step.

## Files

- `env/`: kinematics, collision, the joint-space grid (occupancy, clearance,
  free-cell graph), layouts, tasks and query sets, reference planner, scoring;
  the `check_*` scripts check the environment and planning API
- `a_star.py`, `rrt_star.py`: grid A* and RRT* planners with a GIF demo
- `diffusion.py`: cosine schedule, conditioning, denoiser, sampler
- `sample_dataset.py`, `train.py`, `eval.py`, `demo.py`: dataset generation,
  training, evaluation and single-task demo

`dataset/` and `cache/` are not tracked; checkpoints stay in `cache/`.
