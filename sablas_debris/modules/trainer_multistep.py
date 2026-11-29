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
    chained K-step construction. Use with WindowDataset."""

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

    def compute_loss(self, state, obstacle, u_nominal, state_error, eps, eps_deriv, eps_action):
        """Loss and accuracy vector [h>=0 on safe, h<0 on dang, deriv>0 on safe / dang / mid]."""
        bs, K, k, n = u_nominal.shape[0], u_nominal.shape[1], obstacle.shape[2], state.shape[2]
        xbar, u = self.unroll(state, obstacle, u_nominal, state_error)
        s_now, o_now = state[:, :K].reshape(bs * K, n), obstacle[:, :K].reshape(bs * K, k, n)
        o_next = obstacle[:, 1:].reshape(bs * K, k, n)
        safe_mask, dang_mask, mid_mask = self.get_mask(s_now, o_now)

        h = self.cbf(s_now, o_now)                                     # real states
        h_next = self.cbf(xbar.reshape(bs * K, n), o_next)             # chained states, real next obstacles
        deriv_cond = (h_next - h) / self.dt + h

        num_safe, num_dang, num_mid = torch.sum(safe_mask), torch.sum(dang_mask), torch.sum(mid_mask)
        relu = nn.ReLU()
        loss_h_safe = torch.sum(relu(eps - h) * safe_mask) / (1e-5 + num_safe)
        loss_h_dang = torch.sum(relu(h + eps) * dang_mask) / (1e-5 + num_dang)
        loss_d_safe = torch.sum(relu(eps_deriv - deriv_cond) * safe_mask) / (1e-5 + num_safe)
        loss_d_dang = torch.sum(relu(eps_deriv - deriv_cond) * dang_mask) / (1e-5 + num_dang)
        loss_d_mid = torch.sum(relu(eps_deriv - deriv_cond) * mid_mask) / (1e-5 + num_mid)
        loss_action = torch.mean(relu(torch.abs(u - u_nominal) - eps_action))
        loss = (loss_h_safe + loss_h_dang + loss_d_safe + loss_d_dang + loss_d_mid
                + loss_action * self.action_loss_weight)

        with torch.no_grad():
            acc = torch.stack([torch.sum((h >= 0).float() * safe_mask) / (1e-5 + num_safe),
                               torch.sum((h < 0).float() * dang_mask) / (1e-5 + num_dang),
                               torch.sum((deriv_cond > 0).float() * safe_mask) / (1e-5 + num_safe),
                               torch.sum((deriv_cond > 0).float() * dang_mask) / (1e-5 + num_dang),
                               torch.sum((deriv_cond > 0).float() * mid_mask) / (1e-5 + num_mid)])
        return loss, acc

    def train_cbf_and_controller(self, batch_size=1024, opt_iter=100, eps=0.1, eps_deriv=0.03, eps_action=0.2):
        """opt_iter joint Adam steps on batches of windows. Returns mean loss and mean accuracy vector."""
        loss_np, acc_np = 0.0, np.zeros((5,), dtype=np.float32)
        for _ in range(opt_iter):
            batch = [torch.from_numpy(a) for a in self.dataset.sample_data(batch_size)]
            if self.gpu_id >= 0:
                batch = [t.cuda(self.gpu_id) for t in batch]
            loss, acc = self.compute_loss(*batch, eps, eps_deriv, eps_action)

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
        return loss_np / opt_iter, acc_np / opt_iter
