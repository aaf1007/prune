"""Pack trained weights for the page, plus a reference rollout so the shader can be checked against MLX.  python export.py NAME"""
import base64, sys, numpy as np, mlx.core as mx
from nca import *
from target import SEED
run = sys.argv[1]; m = NCA(); m.load_weights(f"runs/{run}/model.npz")
flat = m.flat().astype("<f4"); n = flat.size
open("../web/weights.js", "w").write(f"// {n:,} trained numbers (float32, base64). train/export.py writes this file.\nconst WEIGHTS = new Float32Array(Uint8Array.from(atob(\"" + base64.b64encode(flat.tobytes()).decode() + "\"), c => c.charCodeAt(0)).buffer);\n")
x = np.zeros((1, D, H, W, CH), np.float32); x[:, SEED[0], SEED[1], SEED[2], [3, 10, 11, 12]] = 1
_, y, _ = m.rollout(mx.array(x.reshape(1, CELLS, CH)), mx.eye(4)[mx.array([2])], 1, 40)
np.array(y)[0].astype("<f4").tofile("runs/ref.bin"); print(n, "weights exported; reference has", int((y[..., 3] > .1).sum()), "cells after 40 steps")
