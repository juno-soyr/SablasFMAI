# SABLAS for orbital debris avoidance

A spacecraft has to fly to a goal point near its reference orbit without entering the keep-out zone of any piece of debris.
The controller and the barrier function are trained with SABLAS, using the authors' reference code with an orbital environment added.

**Paper:** Z. Qin, D. Sun, C. Fan, _SABLAS: Learning Safe Control for Black-box Dynamical Systems_, IEEE RA-L 2022, [arXiv:2201.01918v2](https://arxiv.org/abs/2201.01918).
Section, equation and algorithm numbers below refer to that version.

**Reference code:** [MIT-REALM/sablas](https://github.com/MIT-REALM/sablas), copied into [sablas_debris/](sablas_debris/) at upstream commit `2ba1c5c`.
The upstream drone, ship and dicar examples are still there and unchanged; [sablas_debris/README.md](sablas_debris/README.md) is the upstream README for them.

## Quick start

Install the dependencies (`pip install -r requirements.txt`), then run everything from `sablas_debris/`:

```bash
cd sablas_debris
python -m envs.env_orbit                         # sanity check: nominal controller only, no learning
python scripts/train_debris.py                   # SABLAS one-step trainer (default --horizon 1)
python scripts/train_debris.py --horizon 5       # multi-step variant with an analytic barrier, see below
python scripts/eval_debris.py --episodes 200 --plot
```

Training updates the networks every 5000 environment steps. Each controller is scored on the episodes it runs before the next update: the fraction that reach the goal without a collision. The best-scoring weights are kept as `data/debris_cbf_weights.pth` and `data/debris_controller_weights.pth`, which the evaluation scripts load; the latest weights are saved as `data/debris_*_weights_last.pth`. A new run overwrites both.
A GPU is used automatically when PyTorch can see one; `--device cpu|cuda` forces a choice.
`data/` is git-ignored, so trained weights are not in the repository.

## Layout

| File | Role | Paper |
| --- | --- | --- |
| [envs/env_orbit.py](sablas_debris/envs/env_orbit.py) | The environment: CW dynamics, static debris field, nominal model and nominal controller | Sec. III-A, IV-A, V-A |
| [envs/cw_env.py](sablas_debris/envs/cw_env.py) | Orbital constants (mean motion, keep-out radius, thrust limit) and the CW matrix | — |
| [modules/network.py](sablas_debris/modules/network.py) | Barrier network `CBF` and controller `NNController` (upstream, unchanged) | Sec. III-B, III-C, V-D |
| [modules/dataset.py](sablas_debris/modules/dataset.py) | Replay buffers split into safe / dangerous / middle | Sec. III-C, Alg. 1 |
| [modules/trainer.py](sablas_debris/modules/trainer.py) | One-step SABLAS loss and optimisation (upstream, unchanged) | Sec. IV-B, Eq. (3)–(8), Alg. 1 |
| [modules/trainer_multistep.py](sablas_debris/modules/trainer_multistep.py) | Multi-step variant with an analytic barrier (not in the paper) | extension of Eq. (7) |
| [scripts/train_debris.py](sablas_debris/scripts/train_debris.py) | Training loop | Alg. 1 |
| [scripts/eval_debris.py](sablas_debris/scripts/eval_debris.py) | Collision rate, minimum separation, trajectory plot | Sec. V-B |
| [scripts/test_debris.py](sablas_debris/scripts/test_debris.py) | Learned controller vs nominal controller on the same held-out episodes | Sec. V-B |
| [scripts/diagnose_debris.py](sablas_debris/scripts/diagnose_debris.py) | Checks a trained barrier for collapse (h vs distance, dead units) | — |
| [scripts/test_multistep.py](sablas_debris/scripts/test_multistep.py) | Unit checks of the multi-step construction | Thm. 1 |

The full list of changes against upstream is in [sablas_debris/CHANGES_DEBRIS.md](sablas_debris/CHANGES_DEBRIS.md).

## The environment: `envs/env_orbit.py`

The orbital version of the upstream drone environment (`env_drone.Drone`), changed element by element; the mapping is in the module docstring.

**Task.** A 20 km cube centred on the reference orbit holds 16 static debris pieces.
Each episode samples a start and a goal at least 3 km from every piece; the episode ends when the spacecraft is within 1 km of the goal or after 600 steps of 10 s.
The controller observes the 8 nearest pieces, sorted by distance.
_Paper: the initial set `S0` and dangerous set `Sd` of Definition 2 (Sec. III-A); dangerous means closer than 2.5 km to a piece. Static obstacles, as in the paper's training setup (Sec. V-D)._

**Dynamics.** Clohessy-Wiltshire relative motion in the LVLH frame (radial x, along-track y, cross-track z), with thrust as an acceleration of at most 0.05 m/s² per axis:

```
x'' =  3n²x + 2n y' + ux
y'' = -2n x'        + uy
z'' = -n²z          + uz
```

The real step integrates this with RK4 plus a random disturbance acceleration (piecewise constant, resampled with probability 0.05 per step), as the drone environment does.
_Paper: the black-box system `ṡ = f(s, u)` of Definition 1. Here `f` is known to the simulator but not to the learner, which sees only states before and after a step._

**Nominal model.** The same CW equation without the disturbance, stepped with Euler: [`nominal_dynamics_torch`](sablas_debris/envs/env_orbit.py#L180).
This analytic model is what the trainer differentiates through; nothing is learned for it.
`state_error = (s_real(t+Δt) − s_nominal(t+Δt)) / Δt` is the disturbance plus the Euler error, and is an input to the controller.
_Paper: `f_nom` of Sec. IV-A. The paper fits `f_nom` from data (Sec. V-D); using the analytic CW model is allowed since the paper leaves the choice of `f_nom` open._

**Nominal controller.** [`nominal_controller`](sablas_debris/envs/env_orbit.py#L188) cancels the CW drift and applies a speed-limited PD law towards the goal. It ignores debris.
On its own it reaches the goal in 50 of 50 episodes and enters a keep-out zone in about 15 of 50.
_Paper: `π_nom` of Sec. III-C and V-A, a controller "purely for goal-reaching"._

**Units.** The upstream trainer uses unit-less constants (`dt = 0.1`, `α(h) = h`), so the environment works in scaled units: positions in km, velocities in 10 m/s, time in 100 s, thrust normalised to |u| ≤ 1.
In these units `dt = 0.1`, `dang_dist = 2.5` and `safe_dist = 5.0`.

## The learner: `modules/`

The networks, the dataset and the one-step trainer are the authors' code.

**Barrier** — [`CBF`](sablas_debris/modules/network.py#L6). A shared MLP applied to each `state − obstacle` difference, giving one `h` per observed piece; the state is safe when every `h` is non-negative.
_Paper: the neural CBF `h(s; Ω)` of Sec. III-B/C._

**Controller** — [`NNController`](sablas_debris/modules/network.py#L48). Encodes each piece with a shared MLP, max-pools over the pieces, combines this with the nominal command and `state_error`, and outputs a bounded correction added to the nominal command.
_Paper: `π(s; Θ)` of Sec. III-C. The residual form and the `state_error` input come from the authors' code._

**Loss** — [`Trainer.train_cbf_and_controller`](sablas_debris/modules/trainer.py#L176).

| Term | Enforces | Paper |
| --- | --- | --- |
| `loss_h_safe` | `h ≥ 0` on safe states | `L0`, Eq. (3) |
| `loss_h_dang` | `h < 0` on dangerous states | `Ld`, Eq. (3) |
| `loss_deriv_safe/dang/mid` | `(h_next − h)/Δt + h ≥ 0` | `Lp3`, Eq. (7) |
| `loss_action` | stay close to the nominal command | `Lg`, Eq. (4) |

The core of the method is the next-state construction ([trainer.py:202-208](sablas_debris/modules/trainer.py#L202-L208), shortened):

```python
state_next_nominal   = state + self.nominal_dynamics(state, u) * self.dt
state_next_with_grad = state_next_nominal + (state_next - state_next_nominal).detach()
h_next = self.cbf(state_next_with_grad, obstacle)
```

`state_next_with_grad` has the value of the real next state and the gradient of the nominal model with respect to `u`.
_Paper: Sec. IV-B, Eq. (7), Theorem 1._

## Training: `scripts/train_debris.py`

Runs the current controller (one episode at a time), stores every transition, and calls the trainer every 5000 steps, for 10⁶ steps by default.
_Paper: Alg. 1 and the 10⁶ samples of Sec. V-D._

`--horizon` selects the trainer:

- **`--horizon 1` (default): SABLAS as in the paper.** Uses `modules/trainer.py` unchanged; the barrier and the controller are learned together.
- **`--horizon K > 1`: multi-step variant.** Uses [`MultiStepTrainer`](sablas_debris/modules/trainer_multistep.py#L83), which is not in the paper or the authors' code. It differs in three ways:
  - The next-state construction is chained over `K` consecutive real transitions, so the gradient reaches every earlier command in the window. One thrust step changes the velocity but not the position, so a one-step look-ahead gives the controller very little gradient.
  - **The barrier is not learned.** It is the fixed formula [`analytic_h`](sablas_debris/modules/trainer_multistep.py#L121), `h = (d − dang_dist)·a_max − max(closing speed, 0)²`, which is negative when the spacecraft can no longer stop before the keep-out zone. Only the controller is trained; the saved CBF weights stay at their initial values.
  - The derivative condition is dropped inside the keep-out zone (`--dang-deriv-weight 0`), ramped in over the first 20 updates (`--deriv-warmup`), and the command is clamped to |u| ≤ 1 inside the nominal model.

  `--a-max`, `--dang-deriv-weight` and `--deriv-warmup` only affect this variant.

**Settings that differ from the paper.** Command-line defaults in `train_debris.py`:

| Flag | Default | Upstream / paper |
| --- | --- | --- |
| `--eps-action` (allowed deviation from `u_nom` before it is penalised) | 1.0 | 0.2 |
| `--eps-deriv` (margin on the derivative condition) | 0.3 | 0.03 |
| `--explore-noise` (std of noise added to the command while collecting data) | 0.1 | 0 |

The paper's setup in this environment is therefore:

```bash
python scripts/train_debris.py --eps-action 0.2 --eps-deriv 0.03 --explore-noise 0
```

## Status

- Short runs (10k–30k steps) of `--horizon 1` learn a barrier that is non-negative almost everywhere, including inside the keep-out zone (dangerous-state accuracy near 0). `scripts/diagnose_debris.py` shows this on a trained model. No full 10⁶-step run with the current code has been evaluated yet.
- The trainer compares `h` and `h_next` per obstacle slot. The orbit environment sorts the observed pieces by distance, so the upstream choice of evaluating `h_next` on the current obstacle list keeps each slot on the same piece.

## What is not from the paper

| Component | Source |
| --- | --- |
| CW dynamics, LVLH frame, debris field, scaled units | This project ([env_orbit.py](sablas_debris/envs/env_orbit.py)) |
| Layer sizes, max-pooling, residual controller output, `state_error` input | Authors' code, `modules/network.py` |
| Replay buffers, middle class, loss margins, action-loss weight, controller learning rate 5e-4 | Authors' code, `modules/dataset.py`, `modules/trainer.py` |
| Multi-step loss, analytic barrier, exploration noise, changed `eps_action` / `eps_deriv` | This project ([trainer_multistep.py](sablas_debris/modules/trainer_multistep.py), [train_debris.py](sablas_debris/scripts/train_debris.py)) |

## References

- [S1] Z. Qin, D. Sun, C. Fan, _SABLAS: Learning Safe Control for Black-box Dynamical Systems_, IEEE RA-L 2022. [arXiv:2201.01918](https://arxiv.org/abs/2201.01918)
- [S2] Z. Qin, K. Zhang, Y. Chen, J. Chen, C. Fan, _Learning Safe Multi-Agent Control with Decentralized Neural Barrier Certificates_, ICLR 2021. [arXiv:2101.05436](https://arxiv.org/abs/2101.05436). The per-obstacle barrier and shared encoder.
- [S3] C. Qi, H. Su, K. Mo, L. Guibas, _PointNet_, CVPR 2017; M. Zaheer et al., _Deep Sets_, NeurIPS 2017, [arXiv:1703.06114](https://arxiv.org/abs/1703.06114). A shared MLP per element with max-pooling, as used by the controller.
- [A1] A. Ames, S. Coogan, M. Egerstedt, G. Notomista, K. Sreenath, P. Tabuada, _Control Barrier Functions: Theory and Applications_, ECC 2019. [arXiv:1903.11199](https://arxiv.org/abs/1903.11199)
- [A2] C. Dawson, S. Gao, C. Fan, _Safe Control with Learned Certificates: A Survey of Neural Lyapunov, Barrier, and Contraction Methods_, IEEE T-RO 2023. [arXiv:2202.11762](https://arxiv.org/abs/2202.11762)

Background reading on numerical integration is in [READING_LIST.md](READING_LIST.md).
