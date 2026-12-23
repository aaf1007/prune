"""Write a reference gradient, so the page's own trainer (web/trainer.js) can be checked against MLX.  python slope.py NAME
One spring tree, two units muted, 12 steps forward and back: the start state, the end state, and the slope of every weight."""
import sys, numpy as np, mlx.core as mx, mlx.nn as nn
from nca import *
from target import SEED, signals
T, TICK, DEAD = 12, 640, [65, 148]
m = NCA(); m.load_weights(f"runs/{sys.argv[1]}/model.npz"); one = mx.eye(4)[:1]; full = np.load("runs/target.npy")
goal = np.concatenate([full.reshape(4, CELLS, 4)[0], signals(full).reshape(4, CELLS, -1)[0]], 1).astype(np.float32); size = goal[:, 3].sum(); A = goal.shape[1]
x = np.zeros((1, D, H, W, CH), np.float32); x[:, SEED[0], SEED[1], SEED[2], [3, 10, 11, 12]] = 1
start = m.rollout(mx.array(x.reshape(1, CELLS, CH)), one, 1, 60)[1]
gain = np.ones(HID, np.float32); gain[DEAD] = 0; G = mx.array(gain); p = [mx.array(m.l1.weight[:, :CH * FILTERS]), m.bias(one)[0], mx.array(m.l2.weight)]
m.l2.weight = p[2] * G; x0, _, went = m.rollout(start, one, TICK, T); went = np.stack([np.array(w)[0] for w in went]); x0 = x0[0]
ids, _, nb = cell_list(((went.max(0) > 0) | (np.array(x0[:, 3]) != 0))[None]); nb = mx.array(nb); y = mx.array(goal[ids]); lists = []
for w in went[:, ids]: go = np.nonzero(w)[0].astype(np.int32); slot = np.full(len(ids), -1, np.int32); slot[go] = np.arange(len(go)); lists.append((mx.array(go), mx.array(slot)))
def loss(p, x):
    for go, slot in lists: x = x.at[go].add((nn.relu(perceive(x, go, slot, nb) @ p[0].T + p[1]) * G) @ p[2].T); x = x * alive(x, nb)
    l = ((x[:, :4] - y[:, :4]) ** 2).sum() + .02 * mx.maximum(mx.abs(x) - 2, 0).sum() + .25 * (mx.maximum(x[:, 3] - .04, 0) * (1 - y[:, 3])).sum()
    return (l + .5 * (((x[:, 4:A] - y[:, 4:]) ** 2).sum(1) * mx.stop_gradient(x[:, 3] > .1)).sum()) / size, x
(l, end), g = mx.value_and_grad(loss)(p, x0[mx.array(ids)])
out = np.zeros((CELLS, CH), np.float32); out[ids] = np.array(end)
def flat(a, b, c): m.l1.weight = mx.concatenate([a, mx.zeros((HID, SEASONS))], 1); m.l1.bias = b; m.l2.weight = c; return m.flat()[:18624]
np.concatenate([np.array(start)[0].ravel(), out.ravel(), flat(*p), flat(*g)]).astype("<f4").tofile("runs/slope.bin"); print("loss %.4f, %d cells, gradient norms" % (l.item(), len(ids)), [round(float(mx.linalg.norm(q)), 4) for q in g])
