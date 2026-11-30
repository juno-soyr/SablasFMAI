# Orbit debris-field changes to MIT-REALM/sablas

Base: upstream commit 2ba1c5c (2021-09-17). Everything not listed here is unchanged.

## Modified
- `modules/dataset.py`: `add_data(..., obstacle_next=None)` also stores the next obstacles
  (None = same as `obstacle`); `sample_data` still returns the upstream 5 arrays.
- `modules/trainer.py` and `modules/network.py`: identical to upstream.

## Added
- `envs/cw_env.py`: orbital constants and CW matrix used by the orbit env (also contains the
  earlier ECI/J2 moving-debris simulator, no longer used by any env).
- `envs/env_orbit.py`: go-to-goal through a static debris field with CW dynamics, the orbital
  analogue of `env_drone.Drone`, in scaled units (positions / 1 km, velocities / 10 m/s, time unit
  100 s so dt = 0.1, control normalised by u_max). Keep-out `dang_dist` = 2.5, `safe_dist` = 5.0.
  The nominal model given to the trainer is the analytical CW model (`nominal_dynamics_torch`).
- `scripts/train_debris.py`, `scripts/test_debris.py`.

## Run (from the repo root; needs torch)
    python scripts/train_debris.py --steps 1000000            # GPU is used automatically if CUDA is available
    python scripts/train_debris.py --device cpu|cuda          # force a device
    python scripts/test_debris.py --episodes 200

## Faithful-baseline notes
- No exploration noise, no error-signal gain, no multi-step loss, no run-time shield, action
  loss weight 0.1 and eps_action 0.2 as upstream.
- Upstream samples from all three class buffers, so the training script waits until each has data.
- `scripts/train_drone.py` still works (static obstacles via the default `obstacle_next=None`).
- GPU: `train_debris.py --device` moves the networks to CUDA before the Trainer builds its optimisers
  (upstream's `gpu_id` only moves the batches). Data collection uses a CPU copy of the controller that is
  refreshed after every update; saved weights are always CPU tensors. Needs a CUDA build of PyTorch.
- Finding from a first full run: with upstream's eps_action = 0.2 the controller is pinned at +/-0.2 u_max
  (~0.01 m/s^2, too little to dodge) and the barrier settles at its floor h = eps_deriv = 0.03 inside the
  keep-out zone (loss 0.132, collision rate 1.0). `train_debris.py` therefore exposes `--eps-action` (default 1.0)
  and `--explore-noise` (default 0.1); use `scripts/diagnose_debris.py` to inspect a run.

## Multi-step loss (new, `modules/trainer_multistep.py`; `modules/trainer.py` stays as above)
- `WindowDataset` stores windows of K consecutive real transitions; `MultiStepTrainer` chains the SABLAS
  construction over them (value = real state, gradient = nominal model through all earlier commands) and
  applies the barrier condition at every step with the real next obstacles. The command is saturated
  (|u| <= 1) inside the nominal model, so there is no gradient through a saturated thruster.
- `train_debris.py --horizon K` (default 1 = the repo's one-step Trainer unchanged); K > 1 uses `MultiStepTrainer`,
  whose barrier is the fixed analytic `h = (d - dang_dist) * a_max - closing^2` (only the controller is trained).
- `scripts/test_multistep.py` (needs torch) checks the chained values, d p[t+2]/d u[t] = dt^2 B,
  the zero gradient under saturation, and that the controller receives a gradient.

## Moving debris (new, `envs/env_orbit_moving.py`)
- `MovingDebrisOrbitEnv(OrbitEnv)`: same spacecraft, debris now drifts under free CW dynamics (exact
  `Phi = expm(A_S dt)`, no thrust, no noise). 12 background pieces on bounded CW relative orbits (stay in the
  field) + 4 conjunction pieces aimed at the nominal go-to-goal path (closest approach at a random step,
  3-20 m/s relative, miss <= 250 m, placed by propagating backwards). Observations carry the real debris velocity.
- `envs/env_orbit.py`: `step` calls `_advance_obstacles()` and `get_obstacle` uses `_obstacle_velocity()`
  (no-op / zeros for the static field, so `OrbitEnv` behaves exactly as before).
- `--moving` flag on `train_debris.py`, `test_debris.py`, `eval_debris.py` (`--plot` is skipped with `--moving`).
  Use `--horizon K > 1` for training: the upstream one-step Trainer assumes the obstacles do not move.
- `python -m envs.env_orbit_moving`: nominal controller alone enters the keep-out zone in 50/50 episodes.
