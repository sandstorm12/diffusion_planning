Diffusion planner — status at start of peak (05:00 MST)

Branch ft/diff_clarisse, pushed to origin.

Model: 1D conv denoiser, 610k params, 100 DDPM steps with a cosine schedule,
endpoints clamped every step. Condition: 45x45 signed-distance map of the
c-space obstacles plus start/goal blobs, and per-waypoint local features sampled
from the same map, so the denoiser sees clearance where it is drawing. Trained
on the 1000 LMDB samples: 800 train / 100 val layouts, 20k steps, batch 128,
seed 0, val noise-MSE ~0.010. Training is reproducible and takes ~2 min on the
3090.

Planning pipeline: 8 samples per query -> keep the shortest collision-free one
-> dense signed-field repair for near-wall points -> snap + per-segment grid A*
splice for any segment still in collision -> reference A* only if that fails.
`python plan_diffusion.py` runs one query in the env exactly like `a_star.py`
(prints start/goal, plan source, validity, steps) and writes `diffusion.gif`;
the last run: start (21, 33), goal (42, 252), raw sample, 32 steps, reached True.

Results (validity: every segment collision-free at 0.2 deg; success: validity
plus endpoints within tolerance; ratio: length / reference A* length):

held-out test layouts (your dataset, 100 unseen layouts)
  validity 1.000  success 1.000  ratio 1.013 (max 1.58)
  84 raw / 6 repaired / 10 spliced / 0 A* fallback — 84 of 100 clean from the model

named layouts (elbowflip, cluttered, fold, open; 80 queries)
  validity 1.000  success 1.000  ratio 1.013 (max 1.83)
  71 raw / 3 repaired / 6 spliced / 0 A* fallback — 71 of 80 clean from the model

fresh unseen layouts (seeds 1000-1099, not in the dataset)
  validity 1.000  success 1.000  ratio 1.010 (max 2.07)
  87 raw / 2 repaired / 10 spliced / 1 A* fallback — 87 of 100 clean from the model

obstacle-count sweep (fresh seeds, 100 queries each)
  4 obstacles:  validity 1.000  ratio 1.018 (max 2.09)  raw-pass 87/100
  8 obstacles:  validity 1.000  ratio 1.026 (max 1.92)  raw-pass 80/100
  10 obstacles: validity 1.000  ratio 1.024 (max 2.07)  raw-pass 80/100

Baselines: reference A* validity 1.000; straight line 0.700 (held-out),
0.825 (named), 0.750 (fresh).

So 580 of 580 unseen queries valid and successful across six sets, ~84% coming
straight out of the model, the rest fixed by projection or short A* splices;
1 query in 580 fell back to the reference plan.
