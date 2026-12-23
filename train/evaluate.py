"""Grow from seed on the full grid, then cut, wait, and change season. Saves a contact sheet to runs/NAME/eval.png.
usage: python evaluate.py NAME [extra_steps_to_check_stability]"""
import sys, numpy as np, mlx.core as mx
from PIL import Image
from nca import *
from preview import render
from target import SEED
run = sys.argv[1]; m = NCA(); m.load_weights(f"runs/{run}/model.npz"); t = np.load("runs/target.npy"); tick = 7
eye = np.eye(4, dtype=np.float32); sea = mx.array(eye); turn = mx.array(eye[[1, 2, 3, 0]])
x = np.zeros((4, D, H, W, CH), np.float32); x[:, SEED[0], SEED[1], SEED[2], [3, 10, 11, 12]] = 1; x = mx.array(x.reshape(4, CELLS, CH))
def go(x, s, n):
    global tick; tick += n; return m.rollout(x, s, tick, n)[1]
vol = lambda x: np.array(x).reshape(4, D, H, W, CH)
def err(x, roll=0):
    v = vol(x)[..., :4]; g = np.roll(t, -roll, 0)
    return " ".join("%.3f/%d" % (((v[i] - g[i]) ** 2).sum() / g[i, ..., 3].sum(), (v[i, ..., 3] > .1).sum()) for i in range(4))
rows = []; snap = lambda x: rows.append(np.hstack([render(v[..., :4], .5, scale=6) for v in vol(x)]))
print("error per cell / cells alive. target cells:", t[..., 3].sum((1, 2, 3)).astype(int))
for n in (40, 60, 100): x = go(x, sea, n); snap(x); print("grow", err(x))
v = vol(x).copy(); v[:, :, 17:] = 0; x = mx.array(v.reshape(4, CELLS, CH))
x = go(x, sea, 60); snap(x); x = go(x, sea, 100); snap(x); print("cut+160", err(x))
x = go(x, turn, 160); snap(x); print("season+160", err(x, 1))
if len(sys.argv) > 2: x = go(x, turn, int(sys.argv[2])); snap(x); print("long", err(x, 1))
print("max |state| %.2f" % mx.abs(x).max().item())
Image.fromarray(np.vstack(rows)).save(f"runs/{run}/eval.png")
