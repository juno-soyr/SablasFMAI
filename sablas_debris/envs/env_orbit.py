"""Spacecraft go-to-goal through a static debris field — the orbital analogue of
env_drone.Drone (the SABLAS drone scenario), element by element.

MAPPING FROM DRONE TO SPACECRAFT
─────────────────────────────────
  env_drone.Drone                           →  OrbitEnv
  ──────────────────────────────────────────────────────────────────────────────
  cube [0, env_size]^3, 500 static points   →  cube [-env_size/2, env_size/2]^3 around
                                               the LVLH origin, `total_obstacle` static
                                               debris pieces (zero LVLH velocity)
  k nearest obstacles observed              →  k nearest debris observed (get_obstacle)
  random start (at rest), random goal,      →  same; both kept dang_dist + INIT_MARGIN
  both > safe_dist from obstacles              away from every debris piece
  double integrator  A_real, B_real         →  Clohessy-Wiltshire  A_real = A_S, B_real = B_S
  A_nominal / B_nominal (or estimated_param)→  same (estimated_param = {'A', 'B'} overrides)
  real step: Euler + piecewise-const noise  →  RK4 (_N_RK4_SUB sub-steps) + piecewise-const
                                               disturbance acceleration (resampled w.p. 0.05)
  nominal step: Euler, no noise             →  same
  nominal controller: LQR  u = -K (s - g)   →  CW-drift cancellation + speed-limited PD to goal
  done: |p - g| < safe_dist or t > max_steps→  done: |p - g| < goal_tol or t > max_steps

Why the field is centred and only ±10 km: holding a position x off the reference orbit
needs |3 n² x| of thrust (tidal term), which reaches U_MAX = 0.05 m/s² at x ≈ 13.6 km.
The field is kept inside that so the nominal controller can always cancel the CW drift.

Obstacle density: the drone's 500 points of radius 0.6 fill ≈ 5.6 % of its 20³ box;
16 debris pieces of radius 2.5 km fill ≈ 13 % of the 20 km box. With the nominal
controller alone ≈ 30 % of episodes enter the keep-out zone, so the dang / mid / safe
replay buffers all fill (run `python -m envs.env_orbit` to check).


CLOHESSY-WILTSHIRE DYNAMICS
────────────────────────────
State s = [x, y, z, vx, vy, vz] in LVLH (radial x, along-track y, cross-track z):

    x'' =  3n²x + 2n y' + ux
    y'' = -2n x'        + uy
    z'' = -n²z          + uz

Scaled for the SABLAS trainer (pos/1 km, vel/10 m/s, time/100 s, dt = 0.1):
    ds/dτ = A_S s + B_S u_norm,   B_S[3:, :] = 0.5 · I,   |u_norm| ≤ 1


REAL vs NOMINAL
───────────────
  nominal:  s' = s + dt · (A_nom s + B_nom u)                              (Euler)
  real:     RK4 of  ds/dτ = A_real s + B_real u + w,  w = [0, 0, 0, w_acc] (noise)

  state_error = (state_next − state_nominal_next) / dt
             = disturbance w  +  Euler truncation error  (+ model error if estimated)
"""
import numpy as np
from envs import cw_env as E

TIME_UNIT = 100.0                                  # s per scaled time unit
POS_SCALE, VEL_SCALE = 1000.0, 10.0                # m, m/s per state unit
SCALE = np.array([POS_SCALE] * 3 + [VEL_SCALE] * 3)

# CW in scaled coordinates: s_s = s / SCALE, tau = t / TIME_UNIT
A_S = TIME_UNIT * (np.diag(1.0 / SCALE) @ E.A_CW @ np.diag(SCALE))
B_S = np.zeros((6, 3))
B_S[3:] = np.eye(3) * (TIME_UNIT * E.U_MAX / VEL_SCALE)

N_S = E.N_MEAN * TIME_UNIT       # scaled mean motion ≈ 0.1107 (rad / scaled-time-unit)
_N_RK4_SUB = 4                   # RK4 sub-steps for the real dynamics


class OrbitEnv(object):

    n_state, m_control, n_pos = 6, 3, 3
    dt = E.DT / TIME_UNIT              # 0.1  (10 s)
    safe_dist = 5000.0 / POS_SCALE     # 5.0 km — trainer's "safe" radius
    dang_dist = E.D_SAFE / POS_SCALE   # 2.5 km — keep-out radius

    def __init__(self,
                 seed=0,
                 k_obstacle=8,
                 total_obstacle=16,
                 env_size=20.0,        # km, cube side (centred on the LVLH origin)
                 goal_tol=1.0,         # km, goal reached
                 max_steps=600,        # 6000 s
                 max_speed=0.5,        # scaled vel (5 m/s), nominal controller speed limit
                 kp=0.2,               # position gain  (1 / scaled time)
                 kv=1.0,               # velocity gain  (1 / scaled time)
                 noise_std=0.05,       # scaled accel  (≈ 5e-3 m/s², 10 % of U_MAX)
                 estimated_param=None,
                 model_error=False):   # True → real step uses ECI + J2 + thruster errors
        assert total_obstacle >= k_obstacle
        self.rng = np.random.default_rng(seed)
        self.k_obstacle = k_obstacle
        self.total_obstacle = total_obstacle
        self.env_size = env_size
        self.goal_tol = goal_tol
        self.max_steps = max_steps
        self.max_speed = max_speed
        self.kp, self.kv = kp, kv
        self.noise_std = noise_std
        self.model_error = model_error
        self.clearance = (E.D_SAFE + E.INIT_MARGIN) / POS_SCALE   # 3.0 km

        # A_real / B_real: used only by the CW-based real step (model_error=False)
        self.A_real = np.array(A_S, dtype=np.float64)
        self.B_real = np.array(B_S, dtype=np.float64)
        if estimated_param is not None:
            self.A_nominal = np.array(estimated_param['A'], dtype=np.float64)
            self.B_nominal = np.array(estimated_param['B'], dtype=np.float64)
        else:
            self.A_nominal = np.array(A_S, dtype=np.float64)
            self.B_nominal = np.array(B_S, dtype=np.float64)

        self.noise = self._sample_noise()
        self.min_sep_m = np.inf
        # ECI hidden state — populated by reset() when model_error=True
        self._ref_eci = None
        self._sc_eci  = None
        self._deb_eci = None

    # ------------------------------------------------------------ episodes
    def _sample_free_point(self):
        """Uniform point in the box at least `clearance` from every obstacle."""
        h = self.env_size / 2
        while True:
            p = self.rng.uniform(-h, h, size=3)
            if np.amin(np.linalg.norm(self.obstacle - p, axis=1)) > self.clearance:
                return p

    def reset(self):
        if self.model_error:
            # Sample a fresh random reference orbit for each episode
            R, T = E._random_frame(1, self.rng)
            vc = np.sqrt(E.MU / E.A_REF)
            self._ref_eci = np.concatenate([R[0] * E.A_REF, T[0] * vc])  # (6,) physical ECI

        h = self.env_size / 2
        self.obstacle = self.rng.uniform(-h, h, size=(self.total_obstacle, 3))
        start = self._sample_free_point()
        goal = self._sample_free_point()
        while np.linalg.norm(goal - start) < self.goal_tol:
            goal = self._sample_free_point()
        self.state = np.concatenate([start, np.zeros(3)]).astype(np.float32)
        self.goal = np.concatenate([goal, np.zeros(3)]).astype(np.float32)
        self.num_steps = 0
        self.min_sep_m = np.inf

        if self.model_error:
            self._init_eci_states()

        return self.state.copy(), self.get_obstacle(self.state), self.get_goal(self.state)

    def step(self, u):
        u = np.clip(np.asarray(u, dtype=np.float64), -1.0, 1.0)
        s = self.state.astype(np.float64)
        obstacle_now = self.obstacle.copy()   # capture positions before any advance

        if self.model_error:
            # real: ECI propagation (J2 + thruster efficiency/misalignment/noise)
            state = self._eci_step(u)         # also updates self.obstacle from ECI
        else:
            # real: RK4 of the CW dynamics plus the piecewise-constant disturbance
            noise = self.get_noise()
            h = self.dt / _N_RK4_SUB
            f = lambda x: self.uncertain_dynamics(x, u) + noise
            state = s
            for _ in range(_N_RK4_SUB):
                k1 = f(state)
                k2 = f(state + h / 2 * k1)
                k3 = f(state + h / 2 * k2)
                k4 = f(state + h * k3)
                state = state + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            state = state.astype(np.float32)
            self._advance_obstacles()

        # nominal: one Euler step, no disturbance
        state_nominal = (s + self.nominal_dynamics(s, u) * self.dt).astype(np.float32)

        # interpolated minimum separation to every obstacle (not only the k observed)
        rel_now = (obstacle_now - s[None, :3]) * POS_SCALE
        rel_nxt = (self.obstacle - state[None, :3].astype(np.float64)) * POS_SCALE
        self.min_sep_m = min(self.min_sep_m, float(E.segment_min_dist(rel_now, rel_nxt).min()))

        obstacle = self.get_obstacle(state)
        goal = self.get_goal(state)
        self.state = state
        done = bool(np.linalg.norm(state[:3] - goal[:3]) < self.goal_tol
                    or self.num_steps > self.max_steps)
        self.num_steps += 1
        return state.copy(), state_nominal, obstacle, goal, done

    # ------------------------------------------------------------ ECI black-box helpers
    def _init_eci_states(self):
        """Convert current scaled LVLH state and obstacle positions to ECI."""
        ref_b = self._ref_eci[np.newaxis]                              # (1, 6)

        sc_phys = (self.state.astype(np.float64) * SCALE)[np.newaxis, np.newaxis]  # (1,1,6)
        self._sc_eci = E.from_lvlh(ref_b, sc_phys)[0, 0]              # (6,)

        deb_phys = np.concatenate([
            self.obstacle.astype(np.float64) * POS_SCALE,
            np.zeros((self.total_obstacle, 3))
        ], axis=1)[np.newaxis]                                         # (1, N, 6)
        self._deb_eci = E.from_lvlh(ref_b, deb_phys)[0]               # (N, 6)

    def _eci_step(self, u):
        """Propagate the ECI system one control period.
        Updates _sc_eci, _ref_eci, _deb_eci and self.obstacle; returns new scaled LVLH state."""
        ref_b = self._ref_eci[np.newaxis]        # (1, 6)
        C, _ = E.lvlh(ref_b)                     # C: (1, 3, 3)

        # Thruster model: efficiency (ETA), misalignment (ROT_ERR), multiplicative noise
        u_phys = u * E.U_MAX                                            # (3,) m/s²
        noise_f = 1.0 + E.NOISE * self.rng.standard_normal()
        u_eff = E.ETA * (u_phys @ E.ROT_ERR.T) * noise_f               # (3,)
        a_eci = C[0] @ u_eff                                            # (3,) ECI

        self._sc_eci  = E.propagate(self._sc_eci[np.newaxis],  E.DT, a_eci[np.newaxis])[0]
        self._ref_eci = E.propagate(self._ref_eci[np.newaxis], E.DT)[0]
        self._deb_eci = E.propagate(self._deb_eci, E.DT)                # (N, 6)

        ref_new_b = self._ref_eci[np.newaxis]
        sc_lvlh = E.to_lvlh(ref_new_b, self._sc_eci[np.newaxis, np.newaxis])[0, 0]  # (6,) physical
        state = (sc_lvlh / SCALE).astype(np.float32)

        deb_lvlh = E.to_lvlh(ref_new_b, self._deb_eci[np.newaxis])[0]  # (N, 6) physical
        self.obstacle = (deb_lvlh[:, :3] / POS_SCALE).astype(np.float32)

        return state

    # ------------------------------------------------------------ dynamics
    def uncertain_dynamics(self, state, u):
        """Real CW model. state (n_state,), u (m_control,) -> dsdt (n_state,)."""
        return self.A_real @ state + self.B_real @ u

    def nominal_dynamics(self, state, u):
        """Nominal CW model. state (n_state,), u (m_control,) -> dsdt (n_state,)."""
        return self.A_nominal @ state + self.B_nominal @ u

    def nominal_dynamics_np(self, state, u):
        """Batched nominal model. state (..., 6), u (..., 3)."""
        return state @ self.A_nominal.T + u @ self.B_nominal.T

    def nominal_dynamics_torch(self, state, u):
        """state (bs, n_state), u (bs, m_control) -> dsdt (bs, n_state); passed to the Trainer."""
        import torch
        A = torch.as_tensor(self.A_nominal, dtype=state.dtype, device=state.device)
        B = torch.as_tensor(self.B_nominal, dtype=state.dtype, device=state.device)
        return state @ A.T + u @ B.T

    # ------------------------------------------------------------ nominal controller
    def nominal_controller(self, state, goal):
        """Go to goal, ignoring obstacles (the drone's LQR, adapted to CW):
            v_des = -kp (p - g), norm-limited to max_speed
            a     = kv (v_des - v) - (A_nom s)_vel        (cancel tidal + Coriolis terms)
            u     = a / B_nom gain, clipped to |u_i| <= 1
        """
        s = np.asarray(state, dtype=np.float64)
        g = np.asarray(goal, dtype=np.float64)
        v_des = -self.kp * (s[:3] - g[:3])
        speed = np.linalg.norm(v_des)
        if speed > self.max_speed:
            v_des = v_des / speed * self.max_speed
        a = self.kv * (v_des - s[3:]) - (self.A_nominal @ s)[3:]
        u = np.linalg.solve(self.B_nominal[3:], a)
        return np.clip(u, -1.0, 1.0).astype(np.float32)

    # ------------------------------------------------------------ observations
    def get_obstacle(self, state):
        """k nearest debris as (k_obstacle, n_state): position, velocity (zero for the static field)."""
        dist = np.linalg.norm(self.obstacle - state[:3], axis=1)
        idx = np.argsort(dist)[:self.k_obstacle]
        obstacle = np.concatenate(
            [self.obstacle[idx], self._obstacle_velocity()[idx]], axis=1)
        return obstacle.astype(np.float32)

    def _obstacle_velocity(self):
        """LVLH velocity of every debris piece, (total_obstacle, 3). Static field: zero."""
        return np.zeros_like(self.obstacle)

    def _advance_obstacles(self):
        """Move the debris by one control period. Static field: nothing to do."""
        pass

    def get_goal(self, state):
        return self.goal.copy()

    def _sample_noise(self):
        return self.rng.normal(size=(self.n_state,)) * self.noise_std

    def get_noise(self):
        """Piecewise-constant disturbance on the velocity derivative (as in env_drone)."""
        if self.rng.uniform() < 0.05:
            self.noise = self._sample_noise()
        noise = np.copy(self.noise)
        noise[:3] = 0
        return noise


if __name__ == '__main__':
    env = OrbitEnv(seed=0)
    reached, steps, cols = 0, [], 0
    for ep in range(50):
        state, obstacle, goal = env.reset()
        done = False
        while not done:
            state, _, obstacle, goal, done = env.step(env.nominal_controller(state, goal))
        ok = np.linalg.norm(state[:3] - goal[:3]) < env.goal_tol
        reached += ok; steps.append(env.num_steps); cols += env.min_sep_m < E.D_SAFE
    print(f'nominal only: reached {reached}/50, mean steps {np.mean(steps):.0f}, '
          f'episodes entering keep-out {cols}/50')
