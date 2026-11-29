"""
Multi-step SABLAS loss for the repo's Trainer (new file; modules/trainer.py is unchanged).

Why. The repo's loss looks one control step ahead. One thrust step changes the velocity but
not the position, so the barrier h(x_next) hardly reacts to the command and the controller
gets almost no gradient. Here a training sample is a WINDOW of K consecutive real
transitions and the SABLAS construction is chained over it:

    x_nom[j+1] = xbar[j] + f_nom(xbar[j], sat(pi(xbar[j]))) * dt
    xbar[j+1]  = x_nom[j+1] + (x_real[j+1] - x_nom[j+1]).detach()

Every xbar[j] still has the VALUE of the real state, but its gradient now reaches the
commands of all earlier steps in the window (d p[t+2] / d u[t] = dt^2 * B). The barrier
condition is applied at every step j with h(x_real[j]) as the reference and
h(xbar[j+1], obstacle[j+1]) as the next value, using the obstacles' real next positions.

Also: the command is saturated (|u| <= 1) inside the nominal model, as the environment
does, so there is no gradient through a saturated thruster.

Additional fixes for the debris environment (see train_debris.py):

a_max (default 0.0 = off): maximum thrust in scaled velocity / scaled time units.
  When > 0, the derivative condition is only enforced on (state, obstacle) pairs where
  the spacecraft can still dodge — i.e. where it has enough thrust to decelerate before
  crossing D_SAFE.  Doomed states that cannot be saved give the barrier a free-lunch
  (stay flat at eps_deriv), so skipping them avoids the constant-barrier collapse.

dang_deriv_weight (default 0.0): weight on the derivative loss inside the keep-out zone.
  Most dangerous states are already doomed, so the derivative condition there is usually
  unsatisfiable.  Setting this to 0 drops it entirely; 1.0 matches the upstream loss.

deriv_warmup (default 20): number of calls to train_cbf_and_controller before the
  derivative losses reach full weight (linear ramp from 0 to 1).  This lets the barrier
  first learn h < 0 inside the keep-out zone and h > 0 outside before being asked to
  satisfy the derivative condition.
"""
import numpy as np
import torch
from torch import nn

from modules.trainer import Trainer


class WindowDataset(object):
    """Replay buffers (safe / dangerous / mid) of windows of K consecutive real transitions.
    One window: state (K+1, n_state), obstacle (K+1, k_obstacle, n_state),
    u_nominal (K, m_control), state_error (K, n_state). The class is decided by the distance
    to the nearest obstacle at the first step of the window."""
    CLASSES = ('safe', 'dang', 'mid')

    def __init__(self, n_state, k_obstacle, m_control, n_pos, buffer_size=10000, safe_dist=1.0, dang_dist=0.6):
        self.n_state, self.k_obstacle, self.m_control, self.n_pos = n_state, k_obstacle, m_control, n_pos
        self.buffer_size, self.safe_dist, self.dang_dist = buffer_size, safe_dist, dang_dist
        self.buffers = {c: [] for c in self.CLASSES}

    def __len__(self):
        return sum(len(b) for b in self.buffers.values())

    def ready(self):
        """True once every class has at least one window (the sampler needs all three)."""
        return all(len(b) > 0 for b in self.buffers.values())

    def add_window(self, state, obstacle, u_nominal, state_error):
        """Add one window (arrays as described in the class docstring)."""
        dist = np.linalg.norm(obstacle[0, :, :self.n_pos] - state[0, :self.n_pos], axis=1).min()
        c = 'dang' if dist < self.dang_dist else ('safe' if dist > self.safe_dist else 'mid')
        buf = self.buffers[c]
        buf.append([np.array(a, dtype=np.float32) for a in (state, obstacle, u_nominal, state_error)])
        del buf[:-self.buffer_size]

    def sample_data(self, batch_size):
        """batch_size windows, one third from each class. Returns state, obstacle, u_nominal, state_error."""
        n_safe = n_dang = batch_size // 3
        sizes = {'safe': n_safe, 'dang': n_dang, 'mid': batch_size - n_safe - n_dang}
        parts = []
        for c in self.CLASSES:
            buf = self.buffers[c]
            idx = np.random.randint(len(buf), size=sizes[c])
            parts.append([np.stack([buf[i][j] for i in idx]) for j in range(4)])
        return [np.concatenate([p[j] for p in parts]) for j in range(4)]


class MultiStepTrainer(Trainer):
    """The repo's Trainer (same networks, optimisers, masks, loss terms and constants) with the
    chained K-step construction. Use with WindowDataset.

    Extra kwargs (beyond Trainer's):
      a_max            float  Max thrust in scaled vel / scaled time (continuous).  0 = no
                              dodgeability filtering (enforce derivative condition everywhere).
      dang_deriv_weight float  Weight on derivative loss inside the keep-out zone (0..1).
      deriv_warmup     int    Updates before derivative losses reach full weight.
    """

    def __init__(self, *args, a_max=0.0, dang_deriv_weight=0.0, deriv_warmup=20,
                 prior_weight=0.5, **kwargs):
        super().__init__(*args, **kwargs)
        self.a_max = a_max
        self.dang_deriv_weight = dang_deriv_weight
        self.deriv_warmup = deriv_warmup
        self.prior_weight = prior_weight
        self._update_count = 0

    def dodge_mask(self, state, obstacle):
        """Float mask (bs, k_obstacle): 1 where the obstacle is still dodgeable with a_max thrust.

        A sample is dodgeable when (d - dang_dist) * a_max > closing_speed^2.
        If self.a_max == 0 returns all-ones (enforce derivative condition everywhere)."""
        if self.a_max == 0:
            return torch.ones(state.shape[0], obstacle.shape[1],
                              dtype=state.dtype, device=state.device)
        n_pos = self.n_pos
        rel_pos = obstacle[:, :, :n_pos] - state[:, None, :n_pos]      # (bs, k, n_pos)
        dist = torch.norm(rel_pos, dim=-1)                              # (bs, k)
        r_hat = rel_pos / (dist.unsqueeze(-1) + 1e-8)                  # unit vec to obstacle
        rel_vel = obstacle[:, :, n_pos:2 * n_pos] - state[:, None, n_pos:2 * n_pos]
        closing = -(r_hat * rel_vel).sum(dim=-1)                        # positive = approaching
        closing_pos = torch.clamp(closing, min=0.0)
        return ((dist - self.dang_dist) * self.a_max > closing_pos ** 2).float()

    def unroll(self, state, obstacle, u_nominal, state_error):
        """state (bs, K+1, n), obstacle (bs, K+1, k, n), u_nominal (bs, K, m), state_error (bs, K, n).
        Returns xbar (bs, K, n): states 1..K with the value of the real states and the gradient of the
        nominal model w.r.t. all earlier commands; and the raw controller outputs u (bs, K, m)."""
        x, xbar, us = state[:, 0], [], []
        for j in range(u_nominal.shape[1]):
            u = self.controller(x, obstacle[:, j], u_nominal[:, j], state_error[:, j])
            x_nominal = x + self.nominal_dynamics(x, torch.clamp(u, -1.0, 1.0)) * self.dt
            x = x_nominal + (state[:, j + 1] - x_nominal).detach()
            xbar.append(x); us.append(u)
        return torch.stack(xbar, 1), torch.stack(us, 1)

    def compute_loss(self, state, obstacle, u_nominal, state_error, eps, eps_deriv, eps_action,
                     deriv_ramp=1.0):
        """Loss and accuracy vector [h>=0 on safe, h<0 on dang, deriv>0 on safe / dang / mid].

        deriv_ramp: scalar in [0, 1] that scales all derivative loss terms (warmup ramp).
        Derivative accuracies are measured only on dodgeable samples (where dodge_mask == 1).
        """
        bs, K, k, n = u_nominal.shape[0], u_nominal.shape[1], obstacle.shape[2], state.shape[2]
        xbar, u = self.unroll(state, obstacle, u_nominal, state_error)
        s_now, o_now = state[:, :K].reshape(bs * K, n), obstacle[:, :K].reshape(bs * K, k, n)
        o_next = obstacle[:, 1:].reshape(bs * K, k, n)
        safe_mask, dang_mask, mid_mask = self.get_mask(s_now, o_now)
        dm = self.dodge_mask(s_now, o_now)                              # (bs*K, k): dodgeable pairs

        h = self.cbf(s_now, o_now)                                     # real states
        h_next = self.cbf(xbar.reshape(bs * K, n), o_next)             # chained states, real next obstacles
        deriv_cond = (h_next - h) / self.dt + h

        num_safe = torch.sum(safe_mask)
        num_dang = torch.sum(dang_mask)
        num_mid = torch.sum(mid_mask)
        num_safe_d = torch.sum(safe_mask * dm)
        num_dang_d = torch.sum(dang_mask * dm)
        num_mid_d = torch.sum(mid_mask * dm)

        relu = nn.ReLU()
        loss_h_safe = torch.sum(relu(eps - h) * safe_mask) / (1e-5 + num_safe)
        loss_h_dang = torch.sum(relu(h + eps) * dang_mask) / (1e-5 + num_dang)
        # derivative condition only on dodgeable pairs; dang term weighted by dang_deriv_weight
        loss_d_safe = deriv_ramp * torch.sum(relu(eps_deriv - deriv_cond) * safe_mask * dm) / (1e-5 + num_safe_d)
        loss_d_dang = (deriv_ramp * self.dang_deriv_weight
                       * torch.sum(relu(eps_deriv - deriv_cond) * dang_mask * dm) / (1e-5 + num_dang_d))
        loss_d_mid = deriv_ramp * torch.sum(relu(eps_deriv - deriv_cond) * mid_mask * dm) / (1e-5 + num_mid_d)
        loss_action = torch.mean(relu(torch.abs(u - u_nominal) - eps_action))

        # Distance prior: h should be eps*tanh(alpha*(d - dang_dist)), i.e. zero at the
        # keep-out boundary, +eps deep in the safe zone, -eps deep in the keep-out zone.
        # This breaks the flat h = eps_deriv local minimum by giving the barrier an
        # explicit distance-based target, active from the first training update.
        if self.prior_weight > 0:
            n_pos = self.n_pos
            dist_p = torch.norm(s_now[:, None, :n_pos] - o_now[:, :, :n_pos], dim=-1)
            alpha = 2.0 / (self.safe_dist - self.dang_dist)
            h_target = eps * torch.tanh(alpha * (dist_p - self.dang_dist))
            loss_prior = self.prior_weight * torch.mean((h - h_target.detach()) ** 2)
        else:
            loss_prior = torch.zeros(1, device=h.device)

        loss = (loss_h_safe + loss_h_dang + loss_d_safe + loss_d_dang + loss_d_mid
                + loss_action * self.action_loss_weight + loss_prior)

        with torch.no_grad():
            acc = torch.stack([
                torch.sum((h >= 0).float() * safe_mask) / (1e-5 + num_safe),
                torch.sum((h < 0).float() * dang_mask) / (1e-5 + num_dang),
                # derivative accuracies measured only on dodgeable samples
                torch.sum((deriv_cond > 0).float() * safe_mask * dm) / (1e-5 + num_safe_d),
                torch.sum((deriv_cond > 0).float() * dang_mask * dm) / (1e-5 + num_dang_d),
                torch.sum((deriv_cond > 0).float() * mid_mask * dm) / (1e-5 + num_mid_d),
            ])
        return loss, acc

    def train_cbf_and_controller(self, batch_size=1024, opt_iter=100, eps=0.1, eps_deriv=0.03, eps_action=0.2):
        """opt_iter joint Adam steps on batches of windows.
        Returns (mean_loss, mean_acc_vector, deriv_ramp) where deriv_ramp is the current
        derivative-loss scale (0 at the start of warmup, 1 afterwards)."""
        deriv_ramp = min(1.0, self._update_count / max(1, self.deriv_warmup))
        loss_np, acc_np = 0.0, np.zeros((5,), dtype=np.float32)
        for _ in range(opt_iter):
            batch = [torch.from_numpy(a) for a in self.dataset.sample_data(batch_size)]
            if self.gpu_id >= 0:
                batch = [t.cuda(self.gpu_id) for t in batch]
            loss, acc = self.compute_loss(*batch, eps, eps_deriv, eps_action, deriv_ramp)

            self.controller_optimizer.zero_grad()
            self.cbf_optimizer.zero_grad()
            loss.backward()
            self.controller_optimizer.step()
            self.cbf_optimizer.step()

            loss_np += loss.detach().cpu().numpy()
            acc_np += acc.detach().cpu().numpy()

        if self.lr_decay_stepsize >= 0:
            self.cbf_lr_scheduler.step()
            self.controller_lr_scheduler.step()
        self._update_count += 1
        return loss_np / opt_iter, acc_np / opt_iter, deriv_ramp
