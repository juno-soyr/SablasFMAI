"""Free-orbit environment with static debris — mimics the SABLAS drone scenario.

Spacecraft follows a natural Clohessy-Wiltshire orbit (zero nominal thrust).
Debris pieces are stationary in the LVLH frame; episodes last one full CW orbit
period (≈570 steps at dt=0.1) so the spacecraft completes a loop through the
debris field.  Same scaled units, interface, and network dimensions as Debris.


MAPPING FROM DRONE TO SPACECRAFT
─────────────────────────────────
The original SABLAS drone environment has:
  • double-integrator dynamics: p'' = u
  • static spherical obstacles at fixed positions
  • nominal controller: PD toward a goal position
  • the SABLAS controller adds a small residual to avoid obstacles

Here each design element is translated to orbital mechanics:

  Drone element              →  Spacecraft equivalent
  ─────────────────────────────────────────────────────────────
  Double integrator p''=u    →  Clohessy-Wiltshire (CW) relative motion:
                                  p'' = A_pos p + A_vel v + u
                                  (CW coupling adds Coriolis and tidal forces)
  Static obstacles           →  Debris at fixed LVLH positions (zero velocity)
  Nominal: PD to goal        →  Nominal: zero thrust (spacecraft coasts on
                                  a natural CW orbit — the orbit itself is the
                                  "goal trajectory" that returns periodically)
  One episode: A → goal B    →  One episode: one complete CW orbit (closed loop)


CLOHESSY-WILTSHIRE DYNAMICS
────────────────────────────
State s = [x, y, z, vx, vy, vz] in LVLH (radial x, along-track y, cross-track z).
Equations of relative motion about a circular reference orbit with mean motion n:

    x'' =  3n²x + 2n vy' + ux       (radial — tidal + Coriolis)
    y'' = -2n vx'       + uy         (along-track — Coriolis only)
    z'' = -n²z          + uz         (cross-track — simple harmonic)

In matrix form:  ds/dt = A_CW s + B u,  where B = [0; I].

Scaled for the SABLAS trainer (pos/1 km, vel/10 m/s, time/100 s):
    ds/dτ = A_S s + B_S u_norm,  dt = 0.1 (one 10 s control period)
    n_s = n · TIME_UNIT ≈ 0.1107 rad / scaled-time-unit
    B_S[3:, :] = I · (TIME_UNIT · U_MAX / VEL_SCALE) = I · 0.5


CLOSED-ORBIT INITIAL CONDITIONS
────────────────────────────────
The CW solution for general ICs (x0, y0, z0, vx0, vy0, vz0) has a secular
along-track drift term unless the closed-orbit condition is satisfied:

    vy0 = -2 · n · x0        (drift-free condition)

With these ICs the exact trajectory is a 2:1 ellipse in the x-y plane:

    x(τ) =  x0 · cos(n_s τ)
    y(τ) = -2·x0 · sin(n_s τ)
    z(τ) = 0
    vx(τ) = -x0 · n_s · sin(n_s τ)
    vy(τ) = -2·x0 · n_s · cos(n_s τ)

Period T = 2π/n_s ≈ 56.7 (scaled) → ORBIT_STEPS ≈ 567 at dt = 0.1.
Orbit semi-axes: radial = x0, along-track = 2·x0  (the 2:1 ratio is exact).


RK4 REAL DYNAMICS vs EULER NOMINAL MODEL
─────────────────────────────────────────
The SABLAS trainer uses a nominal model (Euler CW) and a real model, with the
mismatch captured in state_error.  For this environment:

  Nominal (Euler, one sub-step):
      s_{t+1} = s_t + dt · (A_S s_t + B_S u)                   [O(dt²) error]

  Real (RK4, _N_RK4_SUB sub-steps, h = dt / _N_RK4_SUB):
      k1 = A_S s + B_S u
      k2 = A_S (s + h/2 · k1) + B_S u
      k3 = A_S (s + h/2 · k2) + B_S u
      k4 = A_S (s + h · k3)   + B_S u
      s_{t+1} = s_t + h/6 · (k1 + 2k2 + 2k3 + k4)             [O(h⁴) error]

The RK4 error is O(h⁴) = O((dt/4)⁴) ≈ 10⁻⁷ per step, which yields ~0.8 m
secular drift per orbit vs ~36 m with the Euler nominal alone.

  state_error = (state_next_RK4 − state_next_Euler) / dt

This is the Euler truncation error (small, O(n_s² · dt)), non-zero at every
step — the same real-vs-nominal mismatch structure as the Debris environment.


Scaled units (same as env_debris):
    positions / 1 km, velocities / 10 m/s, time unit = 100 s, dt = 0.1
    dang_dist = 2.5, safe_dist = 5.0 (km)
"""
import numpy as np
from envs.env_debris import TIME_UNIT, POS_SCALE, VEL_SCALE, A_S, B_S
from envs import cw_env as E

# --- orbit parameters ---------------------------------------------------
N_S = E.N_MEAN * TIME_UNIT       # scaled mean motion (rad / scaled-time-unit) ≈ 0.1107
ORBIT_RADIUS = 3.0               # CW orbit radial amplitude (km, scaled); semi-axes 3×6 km
ORBIT_STEPS = 600                # > 2π/N_S / dt ≈ 567 → one full orbit period
N_OBS = 5                        # static obstacles per episode
_N_RK4_SUB = 4                   # RK4 sub-steps for real dynamics (Euler = 1); 4 cuts
                                 # secular orbital drift from ~36 m/orbit to ~0.8 m/orbit

# miss distances from orbit path; range spans dang (<2.5) and mid (2.5–5.0) zones.
# With orbit semi-axes 3×6 km, the spacecraft reaches d > 5 km (safe zone) from any
# obstacle between successive encounters, so the safe replay buffer fills too.
_MISS_MIN = 1.0                  # km (scaled) — closest allowed obstacle approach on orbit
_MISS_MAX = 4.5                  # km (scaled) — furthest placed obstacle

_RADIUS_JITTER = 0.2             # orbit radius varies ±20% each episode for data diversity


class OrbitEnv:
    """Spacecraft on a natural CW orbit, N_OBS static obstacles, nominal = zero thrust.

    The nominal controller returns zero (free drift).  Obstacles are placed at
    random angles along the CW ellipse with random miss distances in [_MISS_MIN,
    _MISS_MAX], so some are within the dang zone on the nominal trajectory (filling
    the dang replay buffer) and others are in the mid / safe zone.
    """

    n_state, m_control, n_pos = 6, 3, 3
    k_obstacle = N_OBS
    dt = E.DT / TIME_UNIT           # 0.1
    safe_dist = 5000.0 / POS_SCALE  # 5.0 (scaled km)
    dang_dist = E.D_SAFE / POS_SCALE  # 2.5 (scaled km)

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.t = 0
        self.state = None
        self.obstacles = None
        self.min_sep_m = np.inf

    # ---------------------------------------------------------------- nominal model

    @staticmethod
    def nominal_dynamics_np(state, u):
        """CW model in scaled units (numpy). state (..., 6), u (..., 3) normalised."""
        return state @ A_S.T + u @ B_S.T

    @staticmethod
    def nominal_dynamics_torch(state, u):
        """Same as nominal_dynamics_np, torch; passed to the Trainer."""
        import torch
        A = torch.as_tensor(A_S, dtype=state.dtype, device=state.device)
        B = torch.as_tensor(B_S, dtype=state.dtype, device=state.device)
        return state @ A.T + u @ B.T

    def nominal_controller(self, state, goal=None):
        """Zero thrust — spacecraft follows the natural free CW orbit."""
        return np.zeros(self.m_control, dtype=np.float32)

    # ---------------------------------------------------------------- orbit helpers

    def _orbit_state(self, x0):
        """Exact CW closed-orbit initial state: (x0, 0, 0, 0, -2·n_s·x0, 0).

        The closed-orbit condition vy = -2·n·x0 must be preserved exactly to
        avoid secular along-track drift over the episode.
        """
        return np.array([x0, 0., 0., 0., -2. * N_S * x0, 0.], dtype=np.float32)

    def _gen_obstacles(self, x0):
        """N_OBS static obstacles near the CW orbit path.

        Each is placed at a random orbit angle θ, offset perpendicular by a
        random miss distance d ~ Uniform(_MISS_MIN, _MISS_MAX).  This ensures
        the orbit passes within ≈d km of each obstacle at angle θ.
        """
        thetas = self.rng.uniform(0, 2 * np.pi, N_OBS)
        orb_pts = np.column_stack([
            x0 * np.cos(thetas),          # radial
            -2. * x0 * np.sin(thetas),    # along-track (2:1 ellipse ratio)
            np.zeros(N_OBS),
        ])
        dirs = self.rng.standard_normal((N_OBS, 3))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-8
        miss = self.rng.uniform(_MISS_MIN, _MISS_MAX, N_OBS)
        pos = orb_pts + miss[:, None] * dirs
        return np.concatenate(
            [pos.astype(np.float32), np.zeros((N_OBS, 3), dtype=np.float32)],
            axis=1,
        )  # (N_OBS, 6)

    # ---------------------------------------------------------------- environment interface

    def reset(self):
        """Start a new episode.  Returns state (6,), obstacles (k, 6), goal (6,).

        Orbit radius varies ±_RADIUS_JITTER per episode for data diversity, while
        the closed-orbit condition (vy = -2·n·x0) is preserved exactly to prevent
        secular along-track drift.
        """
        self.t = 0
        self.min_sep_m = np.inf
        x0 = ORBIT_RADIUS * (1.0 + self.rng.uniform(-_RADIUS_JITTER, _RADIUS_JITTER))
        self.state = self._orbit_state(x0)
        # rejection-sample obstacles: none closer than D_SAFE + INIT_MARGIN at t=0
        for _ in range(200):
            self.obstacles = self._gen_obstacles(x0)
            dists = (np.linalg.norm(
                self.obstacles[:, :self.n_pos] - self.state[None, :self.n_pos],
                axis=1,
            ) * POS_SCALE)
            if dists.min() > E.D_SAFE + E.INIT_MARGIN:
                break
        goal = np.zeros(self.n_state, dtype=np.float32)
        return self.state.copy(), self.obstacles.copy(), goal

    @staticmethod
    def _rk4_step(s, u):
        """One RK4-integrated CW step over dt = DT/TIME_UNIT using _N_RK4_SUB sub-steps h.

        Each sub-step evaluates the CW right-hand side f(s) = A_S s + B_S u four
        times and blends them with the classic 4th-order weights:
            s ← s + h/6 · (k1 + 2·k2 + 2·k3 + k4)
        Local error O(h⁵); global error over one orbit O(h⁴) ≈ 0.8 m vs ~36 m Euler.
        """
        h = (E.DT / TIME_UNIT) / _N_RK4_SUB
        for _ in range(_N_RK4_SUB):
            k1 = s @ A_S.T + u @ B_S.T
            k2 = (s + h / 2 * k1) @ A_S.T + u @ B_S.T
            k3 = (s + h / 2 * k2) @ A_S.T + u @ B_S.T
            k4 = (s + h * k3) @ A_S.T + u @ B_S.T
            s = s + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return s

    def step(self, u):
        """Apply normalised command u (3,) for one dt.

        state_nominal_next: Euler CW (the nominal model, same as env_debris).
        state_next: RK4 CW (~0.8 m/orbit drift vs Euler's ~36 m).
        state_error = (state_next - state_nominal_next) / dt is the Euler
        truncation error, small but non-zero — same relationship as Debris env.
        """
        u = np.clip(np.asarray(u, dtype=np.float64), -1.0, 1.0)
        state_nominal_next = (
            self.state + self.dt * self.nominal_dynamics_np(self.state, u)
        ).astype(np.float32)
        state_next = self._rk4_step(self.state.astype(np.float64), u).astype(np.float32)
        # interpolated minimum separation to track collisions
        rel_now = (self.obstacles[:, :self.n_pos] - self.state[None, :self.n_pos]) * POS_SCALE
        rel_nxt = (self.obstacles[:, :self.n_pos] - state_next[None, :self.n_pos]) * POS_SCALE
        sep = E.segment_min_dist(rel_now, rel_nxt).min()
        self.min_sep_m = min(self.min_sep_m, float(sep))
        self.state = state_next.copy()
        self.t += 1
        done = self.t >= ORBIT_STEPS
        goal = np.zeros(self.n_state, dtype=np.float32)
        return state_next.copy(), state_nominal_next, self.obstacles.copy(), goal, done
