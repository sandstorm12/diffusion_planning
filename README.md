# Diffusion planning for a two-link arm

Trajectory diffusion model for motion planning in configuration space, trained
on A* demonstrations from this testbed and evaluated on unseen layouts.

## Environment

All scripts run in the `diffplan` conda environment (Python 3.10, torch 2.14
with CUDA, numpy, scipy, gymnasium, lmdb, tqdm).

## Pipeline

```
python prepare_data.py      # dataset/astar.lmdb -> cache/diff_data.npz
python train_diffusion.py   # 20000 steps, seed 0 -> cache/diff_model.pt
python eval_diffusion.py    # held-out and named layouts
python eval_fresh.py        # layouts outside the dataset (seeds 1000-1099)
python plan_diffusion.py    # one query in the env -> diffusion.gif
```

`prepare_data.py` resamples the stored A* angles to 32 waypoints uniformly in
arc length and computes the 45x45 clearance map used as condition.

## Method

Cosine-schedule DDPM with 100 steps over 32-waypoint trajectories, conditioned
on the 45x45 clearance map, start and goal blobs, and per-waypoint features
sampled from the same map. Endpoints are clamped at every step. At planning
time eight samples are drawn, the shortest collision-free one is kept, remaining
collisions are fixed by a signed-field projection and segment-wise grid A*
splicing, with the reference A* plan as the last fallback.

## Results

580 of 580 unseen queries are collision-free and reach the goal. 84% come
straight from the model, 15.5% need projection or splicing, 1 falls back to the
reference. Mean path length is 1.01-1.03x the reference A*. Full tables and
figures in `diffusion_planner_report.pdf`.

## Files

- `diffusion.py`: schedule, conditioning, denoiser, sampling
- `eval_diffusion.py`: sampling, repair, splice, scoring
- `plan_diffusion.py`, `a_star.py`, `rrt_star.py`: runnable planners with GIF output
- `env/`: configuration-space grid, layouts, tasks, reference planner

`dataset/` and `cache/` are not tracked; checkpoints stay in `cache/`.
