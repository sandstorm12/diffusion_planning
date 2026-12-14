Diffusion planner — status at start of peak (05:00 MST)

Branch ft/diff_clarisse, pushed to origin.

Model: 1D conv denoiser, 610k params, 100 DDPM steps, endpoints clamped every
step. Condition: 45x45 signed-distance map of the c-space obstacles plus
start/goal blobs, and per-waypoint local features sampled from the same map, so
the denoiser sees clearance where it is drawing. Trained on the 1000 LMDB
samples: 800 train / 100 val layouts, 20k steps, batch 128, seed 0, val noise-MSE
~0.010. Training is reproducible and takes ~2 min on the 3090.

Planning pipeline: 8 samples per query -> keep the shortest collision-free one
-> dense signed-field repair for near-wall points -> snap + per-segment grid A*
splice for any segment still in collision -> reference A* only if that fails.
`python plan_diffusion.py` runs one query in the env exactly like `a_star.py`
(prints start/goal, plan source, validity, steps) and writes `diffusion.gif`;
the last run: start (21, 33), goal (42, 252), raw sample, 32 steps, reached True.

Results (validity: every segment collision-free at 0.2 deg; success: validity
plus endpoints within tolerance; ratio: length / reference A* length):

held-out test layouts (your dataset, 100 unseen layouts)
  validity 1.000  success 1.000  ratio 1.025 (max 2.32)
  81 raw / 9 repaired / 10 spliced / 0 A* fallback — 84 of 100 clean from the model

named layouts (elbowflip, cluttered, fold, open; 80 queries)
  validity 1.000  success 1.000  ratio 1.019 (max 2.61)
  67 raw / 8 repaired / 5 spliced / 0 A* fallback — 69 of 80 clean from the model

fresh unseen layouts (seeds 1000-1099, not in the dataset)
  validity 1.000  success 1.000  ratio 0.997 (max 1.49)
  85 raw / 4 repaired / 8 spliced / 3 A* fallback — 87 of 100 clean from the model

obstacle-count sweep (fresh seeds, 100 queries each)
  4 obstacles:  validity 1.000  ratio 1.019 (max 2.05)  raw-pass 87/100
  8 obstacles:  validity 1.000  ratio 1.033 (max 1.94)  raw-pass 81/100
  10 obstacles: validity 1.000  ratio 1.031 (max 3.15)  raw-pass 81/100

Baselines: reference A* validity 1.000; straight line 0.700 (held-out),
0.825 (named), 0.750 (fresh).

So 580 of 580 unseen queries valid and successful across six sets, ~84% coming
straight out of the model and the rest fixed by projection or short A* splices;
6 queries in 580 fell back to the reference plan.
