"""Unit checks for the multi-step loss (needs torch). Run from the repo root:

    python scripts/test_multistep.py
"""
import os
import sys
sys.path.insert(1, os.path.abspath('.'))

import numpy as np
import torch
from envs.env_debris import Debris, B_S
from modules.network import CBF, NNController
from modules.trainer_multistep import WindowDataset, MultiStepTrainer

K = 3
env = Debris(seed=0)
n, k, m = env.n_state, env.k_obstacle, env.m_control
cbf, ctrl = CBF(n, k, m), NNController(n, k, m)
ds = WindowDataset(n, k, m, env.n_pos, safe_dist=env.safe_dist, dang_dist=env.dang_dist)
tr = MultiStepTrainer(ctrl, cbf, ds, env.nominal_dynamics_torch, n_pos=env.n_pos, dt=env.dt,
                      safe_dist=env.safe_dist, dang_dist=env.dang_dist, action_loss_weight=0.1)

# collect windows with the nominal controller (scaled to stay away from saturation)
wins = []
for _ in range(4):
    s, o, g = env.reset(); S, O, U = [s], [o], []
    for _ in range(K):
        un = 0.5 * env.nominal_controller(s, g)
        s, _, o, g, _ = env.step(un); S.append(s); O.append(o); U.append(un)
    wins.append((np.stack(S), np.stack(O), np.stack(U), np.zeros((K, n))))
    ds.add_window(*wins[-1])
batch = [torch.from_numpy(np.stack([w[j] for w in wins]).astype(np.float32)) for j in range(4)]
state, obstacle, u_nom, err = batch
ok = True


def report(name, passed, detail=''):
    global ok
    ok &= bool(passed)
    print('[{}] {} {}'.format('PASS' if passed else 'FAIL', name, detail))


# 1. every chained state has the value of the real state
xbar, _ = tr.unroll(state, obstacle, u_nom, err)
e = (xbar - state[:, 1:]).abs().max().item()
report('chained states equal the real states', e < 1e-4, '(max abs err {:.1e})'.format(e))


def probe_grads(offset):
    """Gradients of p[t+2] (x) and v[t+1] (x) w.r.t. a probe added to the FIRST command."""
    probe = [torch.full((len(state), m), offset, requires_grad=True) for _ in range(K)]
    it = iter(probe)
    net, tr.controller = tr.controller, (lambda x, o, un, er: un + next(it))
    xb, _ = tr.unroll(state, obstacle, u_nom, err)
    tr.controller = net
    gp = torch.autograd.grad(xb[0, 1, 0], probe[0], allow_unused=True, retain_graph=True)[0]
    gv = torch.autograd.grad(xb[0, 0, 3], probe[0], allow_unused=True)[0]
    return gp, gv


# 2. d p[t+2] / d u[t] = dt^2 * B_velocity ; d v[t+1] / d u[t] = dt * B_velocity
bv = B_S[3, 0]
gp, gv = probe_grads(0.0)
report('d p[t+2] / d u[t] = dt^2 * B', abs(gp[0, 0].item() - env.dt ** 2 * bv) < 1e-6,
       '(got {:.5f}, expected {:.5f})'.format(gp[0, 0].item(), env.dt ** 2 * bv))
report('d v[t+1] / d u[t] = dt * B', abs(gv[0, 0].item() - env.dt * bv) < 1e-6,
       '(got {:.5f}, expected {:.5f})'.format(gv[0, 0].item(), env.dt * bv))

# 3. no gradient through a saturated command
gp_s, gv_s = probe_grads(5.0)
report('no gradient through a saturated thruster',
       (gp_s is None or gp_s.abs().max().item() < 1e-9) and (gv_s is None or gv_s.abs().max().item() < 1e-9))

# 4. one real update step runs and gives finite numbers
loss, acc = tr.compute_loss(state, obstacle, u_nom, err, 0.1, 0.03, 1.0)
report('loss is finite', bool(torch.isfinite(loss)), '(loss {:.3f}, acc {})'.format(loss.item(), acc.numpy().round(2)))
loss.backward()
gc = sum(float(p.grad.abs().sum()) for p in ctrl.parameters() if p.grad is not None)
report('controller receives a nonzero gradient', gc > 0, '(sum |grad| {:.2e})'.format(gc))
sys.exit(0 if ok else 1)
