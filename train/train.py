"""Train one small network to grow, hold, repair and re-dress a bonsai.

  ./run.sh a 6000        # start, or continue if runs/a exists

Each batch mixes four situations the page will put the tree in:
young trees, trees left alone, trees just cut, and trees whose season just changed.

Ten of the twelve private channels are trained to hold where the cell is and how far it is from the surface
(target.signals). No cell is told these: it has to work them out from what its neighbours say, and pass them on.

A few trees in each season's pool are never disturbed at all, so the network also learns to sit still for a long time.

The pool starts as finished trees, so the network first learns to hold one and repair cuts. From the start it also
practises growing from every stage: a tree is rebuilt out to a random distance from the seed, and has to carry on.
"""
import argparse, json, os, time
import numpy as np
import mlx.core as mx
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map, tree_unflatten
from scipy.ndimage import label, binary_dilation
from nca import NCA, CH, CELLS, SEASONS, W, H, D, cell_list
from target import SEED, signals

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="a"); ap.add_argument("--iters", type=int, default=6000)
ap.add_argument("--lr", type=float, default=4e-4); ap.add_argument("--pool", type=int, default=32)
ap.add_argument("--cap", type=float, default=2.5e6, help="most cell updates to backpropagate through at once")
ap.add_argument("--snap", action="store_true", help="also keep the weights at points along the way, for the page's Lab")
ap.add_argument("--stop", type=int, help="end here, on the schedule of a full run")
ap.add_argument("--no-young", action="store_true", help="experiment: never practise growing from young trees")
ap.add_argument("--near", type=int, default=0, help="experiment: only let cells live this close to the target")
ap.add_argument("--resume", action="store_true"); ap.add_argument("--init", help="weights to start from")
A = ap.parse_args()
out = f"runs/{A.run}"; os.makedirs(out, exist_ok=True)

target = np.load("runs/target.npy"); aux = signals(target).reshape(SEASONS, CELLS, -1); target = target.reshape(SEASONS, CELLS, 4); AUX = aux.shape[-1]; solid = target[..., 3].sum(1)
height = (np.arange(CELLS) // W) % H
pos = np.stack(np.unravel_index(np.arange(CELLS), (D, H, W)), 1).astype(np.float32)
# A tree is stored as (cell indices, values): only 6,000 or so of the 76,800 cells are ever occupied.
seed = np.array([np.ravel_multi_index(SEED, (D, H, W))]), np.r_[0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0][None].astype(np.float16)
KEEP = 8  # the undisturbed trees in each season's pool
PER = 2; B = PER * SEASONS; season_of = np.repeat(np.arange(SEASONS), PER); onehot = mx.array(np.eye(SEASONS, dtype=np.float32)[season_of])
def whole(s):
    i = np.nonzero(target[s, :, 3])[0]; return i, np.hstack([target[s, i], aux[s, i], np.zeros((len(i), CH - 4 - AUX), np.float32)]).astype(np.float16)
grown = [whole(s) for s in range(SEASONS)]
pool = [[grown[s]] * A.pool for s in range(SEASONS)]; pool_loss = np.zeros((SEASONS, A.pool)); age = np.zeros((SEASONS, A.pool), int)  # age: steps since it was last planted or cut

FULL = np.ones((3, 3, 3))
def reach(s):
    """How many cells away from the seed each target cell is, walking only through the tree."""
    solid = target[s, :, 3].reshape(D, H, W) > 0; on = np.zeros_like(solid); on[SEED] = True; far = np.full(solid.shape, 999)
    for d in range(200):
        far[on & (far == 999)] = d; new = binary_dilation(on, FULL) & solid | on
        if (new == on).all(): break
        on = new
    return far.ravel()
far = [reach(s) for s in range(SEASONS)]
zone = mx.array(np.stack([binary_dilation(target[s, :, 3].reshape(D, H, W) > 0, FULL, A.near).ravel() for s in season_of]).astype(np.float32)) if A.near else None
def young(s, rng):
    if rng.random() < .3: return seed
    i, x = grown[s]; k = far[s][i] <= rng.integers(0, far[s][i][far[s][i] < 999].max()); return i[k], x[k]
def cut(tree, rng):
    """Slice a tree the way a mouse stroke does, then drop whatever is no longer attached to the roots."""
    i, x = tree; on = x[:, 3] > .1; i, x = i[on], x[on]
    if len(i) < 200: return tree
    v = pos[i] - pos[rng.choice(i)]
    kind = rng.random(); n = rng.normal(size=3); n[1] += np.sign(n[1]) * rng.random() * 2; n /= np.linalg.norm(n)
    if kind < .55: gone = np.abs(v @ n) < rng.uniform(.8, 1.8)                                    # slab
    elif kind < .75: gone = np.linalg.norm(v - (v @ n)[:, None] * n, axis=1) < rng.uniform(2, 5)  # tunnel
    else: gone = np.linalg.norm(v, axis=1) < rng.uniform(4, 11)                                   # bite
    left = ~(gone & (height[i] > 1)); i, x = i[left], x[left]
    g = np.zeros(CELLS, bool); g[i] = True; lab = label(g.reshape(D, H, W), FULL)[0].ravel()[i]
    root = np.unique(lab[height[i] <= 1])
    if len(root) == 0: return tree
    k = np.isin(lab, root); return i[k], x[k]

mx.set_cache_limit(700_000_000)  # hand memory back to the rest of the machine
model = NCA(); A.init and model.load_weights(A.init); opt = optim.Adam(learning_rate=A.lr); start = 0
if A.resume:
    model.load_weights(f"{out}/last.npz" if os.path.exists(f"{out}/last.npz") else f"{out}/model.npz"); start = json.load(open(f"{out}/state.json"))["i"]
    z = np.load(f"{out}/pool.npz"); ends = np.cumsum(z["n"])[:-1]
    flat = list(zip(np.split(z["i"], ends), np.split(z["x"], ends))); pool = [flat[s * A.pool:(s + 1) * A.pool] for s in range(SEASONS)]; age, pool_loss = z["age"], z["loss"]
if start >= (A.stop or A.iters): raise SystemExit(0)  # already done
params = model.trainable_parameters(); mx.eval(params)
mean = tree_unflatten(list(mx.load(f"{out}/model.npz").items())) if A.resume else params  # a running average of the weights is steadier than any one step; it is what ships

@mx.checkpoint
def segment(p, x, lists, nb):  # recomputed on the way back, so memory holds one segment instead of the whole rollout
    model.update(p); bias = model.bias(onehot)
    for t in lists:
        go, slot, who = map(mx.stop_gradient, t); x = model.step(x, bias[who], go, slot, mx.stop_gradient(nb))
    return x

def loss_fn(p, x, lists, nb, sid, tgt, spot, count):
    for i in range(0, len(lists), 10): x = segment(p, x, lists[i:i + 10], nb)
    per = lambda v: mx.zeros(B).at[sid].add(v) / count
    l = per(((x[:, :4] - tgt) ** 2).sum(1))
    spill = per(mx.maximum(mx.abs(x) - 2.0, 0).sum(1))        # keeps channels small enough for half-float textures
    fog = per(mx.maximum(x[:, 3] - .04, 0) * (1 - tgt[:, 3])) # faint cells are cheap under squared error but still count as alive
    lost = per(((x[:, 4:4 + AUX] - spot) ** 2).sum(1) * mx.stop_gradient(x[:, 3] > .1))
    return l.mean() + .02 * spill.mean() + .25 * fog.mean() + .5 * lost.mean(), (x, l, lost)
grads = mx.value_and_grad(loss_fn)

def save(i):
    mx.savez(f"{out}/model.npz", **dict(tree_flatten(mean))); mx.savez(f"{out}/last.npz", **dict(tree_flatten(params))); flat = [t for row in pool for t in row]
    np.savez(f"{out}/pool.npz", age=age, loss=pool_loss, n=[len(t[0]) for t in flat], i=np.concatenate([t[0] for t in flat]), x=np.concatenate([t[1] for t in flat])); json.dump({"i": i}, open(f"{out}/state.json", "w"))

def iterate(i):
    """One update. Everything random comes from i, so a retried step repeats exactly."""
    global params, mean
    rng = np.random.default_rng(i); f = i / A.iters
    opt.learning_rate = A.lr * min(1, (i - start + 1) / 40) * (1 if f < .35 else .4 if f < .65 else .15 if f < .87 else .05)
    pick = np.stack([rng.choice(np.arange(KEEP, A.pool), PER, replace=False) for _ in range(SEASONS)]); s0 = i % SEASONS
    worst = np.argmax(np.where((age[s0] > 96) & (np.arange(A.pool) >= KEEP), pool_loss[s0], -1) + rng.random(A.pool) * 1e-3)  # judge a tree only once it has had time to grow
    pick[s0, 0] = max(worst, KEEP)
    for s in range(SEASONS):
        if rng.random() < .5 or pick[s, 0] == pick[s, 1]: pick[s, 1] = rng.integers(KEEP)
    x = [pool[s][k] for s in range(SEASONS) for k in pick[s]]; old = np.array([age[s, k] for s in range(SEASONS) for k in pick[s]])
    others = [k for k in range(B) if k != s0 * PER and pick[season_of[k], k % PER] >= KEEP]; rng.shuffle(others)
    if i > 600: x[others[0]] = pool[(season_of[others[0]] + rng.integers(1, SEASONS)) % SEASONS][rng.integers(A.pool)]; old[others[0]] = 0
    for k in others[1:3]: x[k] = cut(x[k], rng); old[k] = 0
    if not A.no_young:
      for k in [s0 * PER] * (f < .5 or i % 4 == i // 4 % 4) + others[4:5] * (i % 2 and f < .4): x[k] = young(season_of[k], rng); old[k] = 0
    T = int(rng.choice([12, 20, 28] if f < .4 else [20, 32, 48] if f < .75 else [32, 48, 64]))
    at = np.concatenate([b * CELLS + t[0] for b, t in enumerate(x)]).astype(np.uint32); val = np.concatenate([t[1] for t in x]).astype(np.float32)
    X = mx.zeros((B * CELLS, CH)).at[mx.array(at)].add(mx.array(val)).reshape(B, CELLS, CH)
    X0, _, went = model.rollout(X, onehot, i * 128 + 1, T, stop=lambda n: n > 200_000, zone=zone)
    went = mx.stack(went).reshape(len(went), -1); X0 = X0.reshape(-1, CH)
    T = max(4, int((np.cumsum(np.array(went.astype(mx.int32).sum(1))) <= A.cap).sum())); went = went[:T]
    seen = np.array(mx.maximum(went.max(0), (X0[:, 3] != 0).astype(mx.uint8))) > 0
    ids, sid, nb = cell_list(seen.reshape(B, CELLS)); cell = ids % CELLS; tgt = target[season_of[sid], cell]; lists = []
    for w in np.array(went[:, mx.array(ids)]):
        go = np.nonzero(w)[0].astype(np.int32); slot = np.full(len(ids), -1, np.int32); slot[go] = np.arange(len(go)); lists.append((mx.array(go), mx.array(slot), mx.array(sid[go])))
    near = np.bincount(sid, tgt[:, 3], B); count = np.maximum(near, 60)  # average over what this tree could reach, so a lone seed counts too
    (_, (y, l, lost)), g = grads(params, X0[mx.array(ids)], lists, mx.array(nb), mx.array(sid), mx.array(tgt), mx.array(aux[season_of[sid], cell]), mx.array(count.astype(np.float32)))
    new = opt.apply_gradients(tree_map(lambda t: t / (mx.linalg.norm(t) + 1e-8), g), params); mx.eval(new, opt.state, y, l, lost)
    params = new; model.update(params); mean = tree_map(lambda a, b: a + max(.01, 1 / (i + 2)) * (b - a), mean, params); mx.eval(mean)
    missed = (solid[season_of] - near) * 1.6 / solid[season_of]  # target cells never reached: about their full error
    l = np.array(l) * count / solid[season_of] + missed; y = np.array(y).astype(np.float16)
    if not np.isfinite(l).all(): print(f"{i:5d} diverged: the numbers overflowed", file=log, flush=True); raise SystemExit(0)  # trying again would only repeat it
    for b in range(B):
        k = (sid == b) & (y[:, 3] != 0); s, j = season_of[b], pick[season_of[b], b % PER]
        pool[s][j] = grown[s] if j < KEEP and l[b] > 1.2 else (cell[k], y[k]) if k.any() else seed; pool_loss[s, j] = l[b]; age[s, j] = old[b] + T
    return l, T, len(ids), lost.mean().item()

def snap(i):
    os.makedirs(f"{out}/snap", exist_ok=True); half = lambda p, k: {f"{k}.{n}": np.array(v).astype(np.float16) for n, v in tree_flatten(p)}
    np.savez(f"{out}/snap/{i:05d}.npz", **half(params, "raw"), **half(mean, "mean"))
SNAPS = {0, 5, 10, 20, 35, 50, 75, 100, 150, 200, 300, 400, 550, 750, 1000, 1300, 1700, 2200, 2800, 3500, 4300, 5200}

def exam():
    """Grow from one cell for 160 steps, cut most of it off, wait 160 more: error per target cell and cells alive, per season."""
    eye = mx.eye(SEASONS); x = np.zeros((SEASONS, CELLS, CH), np.float32); x[:, seed[0][0]] = seed[1][0]; said = []
    for tick in (5, 505):
        x = np.array(model.rollout(mx.array(x), eye, tick, 160, stop=lambda n: n > 150_000)[1])
        said.append(" ".join(f"{((x[s, :, :4] - target[s]) ** 2).sum() / solid[s]:.2f}/{(x[s, :, 3] > .1).sum()}" for s in range(SEASONS)))
        x[:, height >= 17] = 0
    return "from seed " + said[0] + "   regrown " + said[1]
log = open(f"{out}/log.txt", "a"); t0 = time.time(); hist = []
for i in range(start, A.stop or A.iters):
    if A.snap and i in SNAPS: snap(i)
    keep = params, tree_map(lambda t: t, opt.state)
    for attempt in range(20):  # a GPU reset caused by any app on the machine cancels our work too: wait and redo the step
        try: l, T, n, lost = iterate(i); break
        except RuntimeError as e:
            params, opt.state = keep[0], tree_map(lambda t: t, keep[1]); model.update(params)
            print(f"{i:5d} retry {attempt}: {str(e)[-60:]}", file=log, flush=True); time.sleep(1.5)
    else: raise SystemExit("GPU unavailable")
    hist.append(np.r_[l.reshape(SEASONS, PER).mean(1), T, n, lost])
    if i % 50 == 0:
        m = np.mean(hist[-50:], 0)
        print(f"{i:5d} loss {m[:4].mean():.4f}  " + " ".join(f"{v:.4f}" for v in m[:4]) + f"  steps {m[4]:.0f} cells {m[5] / B:.0f} signal error {m[6]:.4f}  {time.time() - t0:.0f}s", file=log, flush=True)
    if i % 50 == 49: save(i + 1)
    if i % 250 == 249:
        try:
            print(f"{i:5d} {exam()}", file=log, flush=True); model.update(mean); print(f"  average weights: {exam()}", file=log, flush=True)
        except RuntimeError: pass
        model.update(params)
save(A.stop or A.iters); A.snap and snap(A.stop or A.iters); print("done", file=log, flush=True)
