"""Pack what the page's Lab needs beyond the weights: the four target trees, what each hidden unit listens to,
and how much the tree suffers without it.  python lab.py NAME  (about two minutes: it grows a tree without each unit in turn)"""
import base64, json, os, sys, numpy as np, mlx.core as mx
from nca import *
from target import SEED
run = sys.argv[1]; m = NCA(); m.load_weights(f"runs/{run}/model.npz"); W1, W2 = np.array(m.l1.weight), np.array(m.l2.weight)
t = np.load("runs/target.npy").reshape(SEASONS, CELLS, 4); on = t[..., 3] > 0; eye = mx.eye(SEASONS)
def sprout(n):
    x = np.zeros((n, D, H, W, CH), np.float32); x[:, SEED[0], SEED[1], SEED[2], [3, 10, 11, 12]] = 1; return mx.array(x.reshape(n, CELLS, CH))

# An input counts as listened to if its share of the unit's sum varies a lot from cell to cell.
grown = m.rollout(sprout(SEASONS), eye, 9, 160)[1]; ids, _, nb = cell_list(np.array(grown[..., 3]) > .1)
flat = mx.array(np.array(grown).reshape(-1, CH)[ids]); go = mx.arange(len(ids), dtype=mx.int32); spread = np.array(perceive(flat, go, go, mx.array(nb))).std(0)
listens = np.argsort(-np.abs(W1[:, :CH * FILTERS]) * spread, 1)[:, :2]

cache = f"runs/{run}/alone.npy"  # (unit, season, [error, cells])
if not os.path.exists(cache) or os.path.getmtime(cache) < os.path.getmtime(f"runs/{run}/model.npz") or np.load(cache).ndim < 3:
    start = sprout(SEASONS)
    def score(w):
        m.l2.weight = mx.array(w); v = np.array(m.rollout(start, eye, 9, 120, stop=lambda n: n > 160_000)[1])[..., :4]
        return np.stack([((v - t) ** 2).sum((1, 2)) / on.sum(1), (v[..., 3] > .1).sum(1)], 1)
    out = []
    for u in range(HID): w = W2.copy(); w[:, u] = 0; out.append(score(w))
    np.save(cache, np.array(out)); print("whole network", score(W2).round(2).tolist())
alone = np.load(cache); rank = np.argsort(np.argsort(-alone[..., 0], 0), 0).T  # per season, 0 is the worst unit to lose
print("worst to lose, by season:", [np.argsort(r)[:8].tolist() for r in rank]); print("rank agreement with spring:", np.corrcoef(rank)[0].round(2))
wound = [int(np.argmin(rank[0])), int(np.argmin(alone[:, 0, 1]))]; print("wound", wound)  # one unit that floods the tray when lost, one that stunts the tree
b64 = lambda a: base64.b64encode(a.tobytes()).decode()
lab = {"solid": b64(np.packbits(on.ravel(), bitorder="little")), "colour": b64(np.clip(t[on][:, :3] * 255 + .5, 0, 255).astype(np.uint8)), "listens": listens.tolist(), "rank": rank.tolist(), "wound": wound}
s = "// The target trees and per-unit measurements for the Lab. train/lab.py writes this file.\nconst LAB = " + json.dumps(lab, separators=(",", ":")) + ";\n"
open("../web/labdata.js", "w").write(s); print(len(s) // 1024, "KB")
