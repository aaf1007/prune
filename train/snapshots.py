"""Pack the weights saved during training for the page's Lab, with the error each one reaches when grown from a seed.
usage: python snapshots.py [RUN ...]   (all of experiments.sh by default; runs without snapshots are skipped)"""
import base64, glob, json, os, sys, numpy as np, mlx.core as mx
from mlx.utils import tree_unflatten
from nca import *
from target import SEED
ALL = ["clean", "hot", "cold", "old", "fence"]; t = np.load("runs/target.npy").reshape(SEASONS, CELLS, 4); solid = t[..., 3].sum(1); eye = mx.eye(SEASONS); m = NCA()
x0 = np.zeros((SEASONS, D, H, W, CH), np.float32); x0[:, SEED[0], SEED[1], SEED[2], [3, 10, 11, 12]] = 1; x0 = mx.array(x0.reshape(SEASONS, CELLS, CH))
def measure():
    """Error and cells alive per season after 160 steps from one cell, as the page would show them. Flooding stops the test early."""
    v = np.nan_to_num(np.array(m.rollout(x0, eye, 9, 160, stop=lambda n: n > 150_000)[1])[..., :4], nan=0, posinf=1, neginf=0)
    return ((np.clip(v, 0, 1) - t) ** 2).sum((1, 2)) / solid, (v[..., 3] > .1).sum(1)
out = {}
for run in sys.argv[1:] or ALL:
    files = sorted(glob.glob(f"runs/{run}/snap/*.npz"))
    if not files: continue
    steps, err, cells, w = [], [], [], []; kept = f"runs/{run}/snap/measured.json"; seen = json.load(open(kept)) if os.path.exists(kept) else {}
    for f in files:
        z = mx.load(f); i = str(int(os.path.basename(f)[:5])); m.update(tree_unflatten([(k[5:], v.astype(mx.float32)) for k, v in z.items() if k.startswith("mean.")]))
        if i not in seen: e, c = measure(); seen[i] = [e.round(3).tolist(), c.tolist()]; print(run, i, *seen[i], flush=True)
        steps.append(int(i)); err.append(seen[i][0]); cells.append(seen[i][1]); w.append(m.flat().astype("<f2"))
    json.dump(seen, open(kept, "w")); out[run] = {"steps": steps, "error": err, "cells": cells}; b = base64.b64encode(np.stack(w).tobytes()).decode()
    open(f"../web/run-{run}.js", "w").write(f"// Weights at {len(steps)} points in this run (float16, base64). train/snapshots.py writes this file.\nRUNS.{run}.weights = \"{b}\";\n"); print(run, len(steps), "points,", len(b) // 1024, "KB")
open("../web/training.js", "w").write("// How each training run went. train/snapshots.py writes this file.\nconst RUNS = " + json.dumps(out, separators=(",", ":")) + ";\n")
