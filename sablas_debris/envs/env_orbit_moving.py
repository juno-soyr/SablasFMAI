"""Spacecraft go-to-goal through a MOVING debris field: OrbitEnv with debris that drifts
under the free (unforced) Clohessy-Wiltshire dynamics instead of sitting still in LVLH.

Everything about the spacecraft (dynamics, noise, nominal controller, scaling, goal test,
keep-out radii) is inherited from envs/env_orbit.OrbitEnv. Only the debris changes.

DEBRIS MODEL
────────────
Each piece is a non-cooperative body with its own LVLH state [p; v] (scaled units, like the
spacecraft). It never manoeuvres and has no disturbance, so it is propagated exactly:

    s_deb[t+1] = Phi s_deb[t],     Phi = expm(A_S dt)   (free CW drift)

Two kinds of piece per episode (total_obstacle = n_background + n_conjunction):

  * background (n_background): on bounded (closed) CW relative orbits, so they stay in the
    field for the whole episode instead of drifting away along-track:
        x = A cos(n t + phi),  y = yc - 2 A sin(n t + phi),  z = B cos(n t + psi)
    with A <= env_size/4 so that the along-track excursion yc +/- 2A stays inside the box.
    Speeds up to 2 A n ≈ 0.55 scaled (≈ 5.5 m/s).

  * conjunction (n_conjunction): aimed at the spacecraft. The nominal go-to-goal path from
    the sampled start is simulated; for each piece a closest-approach step k_ca on that
    path, a relative speed in speed_range and a miss distance in [0, miss_max] (perpendicular
    to the relative velocity) are drawn. The state at k_ca is then propagated BACKWARDS
    k_ca steps with Phi^-1 to give the initial state. Without avoidance, each piece passes
    within miss_max of the spacecraft (up to the disturbance's effect on the real path).
    Pieces whose initial position is inside the 3 km start clearance are redrawn.

Observation: get_obstacle returns the k nearest pieces with their real LVLH velocity (not
zero), so the CBF / controller see the relative velocity through state - obstacle.

Training note: modules/trainer.Trainer (horizon 1, upstream) evaluates h_next against the
CURRENT obstacle positions, i.e. it assumes static obstacles. The obstacles' next positions
are stored in the dataset and used by modules/trainer_multistep (train_debris.py --horizon K>1).
"""
import numpy as np
from envs.env_orbit import OrbitEnv, A_S, N_S


def _expm(M, terms=30):
    """Matrix exponential by Taylor series (|M| is small here: |A_S dt| ≈ 0.1)."""
    out, term = np.eye(M.shape[0]), np.eye(M.shape[0])
    for i in range(1, terms):
        term = term @ M / i
        out = out + term
    return out


class MovingDebrisOrbitEnv(OrbitEnv):

    def __init__(self,
                 seed=0,
                 n_conjunction=4,           # pieces aimed at the spacecraft's nominal path
                 n_background=12,           # pieces on bounded CW relative orbits
                 speed_range=(0.3, 2.0),    # scaled relative speed at closest approach (3-20 m/s)
                 miss_max=0.25,             # km, max miss distance of a conjunction (nominal path)
                 **kwargs):
        super().__init__(seed=seed, total_obstacle=n_conjunction + n_background, **kwargs)
        self.n_conjunction, self.n_background = n_conjunction, n_background
        self.speed_range, self.miss_max = speed_range, miss_max
        # debris moves with the real (free) CW model, exactly
        self.Phi = _expm(np.asarray(A_S, dtype=np.float64) * self.dt)
        self.Phi_inv = _expm(-np.asarray(A_S, dtype=np.float64) * self.dt)
        self.debris = np.zeros((self.total_obstacle, self.n_state))

    # ------------------------------------------------------------ debris placement
    def _sample_background(self, n):
        h = self.env_size / 2
        A = self.rng.uniform(0, h / 2, n)
        B = self.rng.uniform(0, h, n) * 0.5
        yc = self.rng.uniform(-1, 1, n) * (h - 2 * A)
        phi, psi = self.rng.uniform(0, 2 * np.pi, (2, n))
        pos = np.stack([A * np.cos(phi), yc - 2 * A * np.sin(phi), B * np.cos(psi)], axis=1)
        vel = N_S * np.stack([-A * np.sin(phi), -2 * A * np.cos(phi), -B * np.sin(psi)], axis=1)
        return np.concatenate([pos, vel], axis=1)

    def _nominal_path(self, start_state, goal_state):
        """Nominal-controller rollout under the nominal model (no noise), until the goal."""
        path = [np.asarray(start_state, dtype=np.float64)]
        for _ in range(self.max_steps):
            s = path[-1]
            if np.linalg.norm(s[:3] - goal_state[:3]) < self.goal_tol:
                break
            u = self.nominal_controller(s, goal_state).astype(np.float64)
            path.append(s + self.dt * self.nominal_dynamics(s, u))
        return np.stack(path)

    def _sample_conjunction(self, path, start):
        """One piece that reaches closest approach with the nominal path at a random step."""
        n_path = len(path)
        lo, hi = max(1, int(0.2 * n_path)), max(2, int(0.9 * n_path))
        for _ in range(100):
            k_ca = int(self.rng.integers(lo, hi))
            vdir = self.rng.standard_normal(3); vdir /= np.linalg.norm(vdir)
            pdir = self.rng.standard_normal(3); pdir -= pdir @ vdir * vdir
            pdir /= np.linalg.norm(pdir)
            speed = self.rng.uniform(*self.speed_range)
            miss = self.rng.uniform(0, self.miss_max)
            p_sc, v_sc = path[min(k_ca, n_path - 1), :3], path[min(k_ca, n_path - 1), 3:]
            s_ca = np.concatenate([p_sc + miss * pdir, v_sc + speed * vdir])
            s0 = np.linalg.matrix_power(self.Phi_inv, k_ca) @ s_ca
            if np.linalg.norm(s0[:3] - start) > self.clearance:
                return s0
        raise RuntimeError('could not place a conjunction piece outside the start clearance')

    # ------------------------------------------------------------ episodes
    def reset(self):
        bg = self._sample_background(self.n_background)
        self.debris, self.obstacle = bg, bg[:, :3].copy()      # start / goal clear of background
        start = self._sample_free_point()
        goal = self._sample_free_point()
        while np.linalg.norm(goal - start) < self.goal_tol:
            goal = self._sample_free_point()
        start_state = np.concatenate([start, np.zeros(3)])
        goal_state = np.concatenate([goal, np.zeros(3)])

        path = self._nominal_path(start_state, goal_state)
        aimed = [self._sample_conjunction(path, start) for _ in range(self.n_conjunction)]
        self.debris = np.concatenate([bg] + [np.reshape(aimed, (-1, self.n_state))], axis=0)
        self.obstacle = self.debris[:, :3].copy()

        self.state = start_state.astype(np.float32)
        self.goal = goal_state.astype(np.float32)
        self.num_steps = 0
        self.min_sep_m = np.inf
        if self.model_error:
            self._init_eci_states()
        return self.state.copy(), self.get_obstacle(self.state), self.get_goal(self.state)

    # ------------------------------------------------------------ debris motion hooks
    def _obstacle_velocity(self):
        return self.debris[:, 3:]

    def _advance_obstacles(self):
        self.debris = self.debris @ self.Phi.T
        self.obstacle = self.debris[:, :3].copy()


if __name__ == '__main__':
    from envs import cw_env as E
    env = MovingDebrisOrbitEnv(seed=0)
    reached, steps, cols = 0, [], 0
    for ep in range(50):
        state, obstacle, goal = env.reset()
        done = False
        while not done:
            state, _, obstacle, goal, done = env.step(env.nominal_controller(state, goal))
        reached += np.linalg.norm(state[:3] - goal[:3]) < env.goal_tol
        steps.append(env.num_steps); cols += env.min_sep_m < E.D_SAFE
    print(f'moving debris, nominal only: reached {reached}/50, mean steps {np.mean(steps):.0f}, '
          f'episodes entering keep-out {cols}/50')
