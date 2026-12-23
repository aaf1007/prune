"""Procedural bonsai targets: one tree, four seasons.

Every season shares the same wood. Only what grows on the twigs changes, so the
network can keep the skeleton and re-dress it when the season input changes.

Arrays are (season, z, y, x, 4) with RGB in display space and alpha 0 or 1.
"""
import numpy as np

W, H, D = 48, 40, 40
SEASONS = ["spring", "summer", "autumn", "winter"]
SEED = (D // 2, 0, 21)  # z, y, x: the one cell everything grows from

def hexc(s):
    return np.array([int(s[i:i + 2], 16) / 255 for i in (0, 2, 4)])

BARK_D, BARK_L = hexc("3d2b26"), hexc("7a5a48")
WOOD_D, WOOD_L = hexc("c98f58"), hexc("f0c98f")
LEAF = {  # underside, body, crown, accent
    "spring": [hexc(c) for c in ("c2476f", "ee8fac", "ffd3dc", "fff4f1")],
    "summer": [hexc(c) for c in ("1f4a35", "3f8a48", "9cc64f", "d3e37a")],
    "autumn": [hexc(c) for c in ("8a1f24", "d9402a", "f58a2c", "ffc648")],
}
SNOW_D, SNOW_L = hexc("a9c1dc"), hexc("fbfdff")

def catmull(pts, n=60):
    p = np.array(pts, float)
    p = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    out = []
    for i in range(1, len(p) - 2):
        t = np.linspace(0, 1, n, endpoint=False)[:, None]
        a, b, c, d = p[i - 1], p[i], p[i + 1], p[i + 2]
        out.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t**2 + (3 * b - a - 3 * c + d) * t**3))
    return np.vstack(out + [p[-2][None]])

Z, Y, X = np.meshgrid(np.arange(D), np.arange(H), np.arange(W), indexing="ij")
P = np.stack([X, Y, Z], -1).astype(float)
C = np.array([0, 0, D / 2])  # branch points below are written with z relative to the centre plane

def tube(pts, r0, r1, power=1.0):
    """Returns (distance to axis / radius, radius) for a tapered curve."""
    c = catmull(pts) + C
    s = np.linspace(0, 1, len(c)) ** power
    r = r0 + (r1 - r0) * s
    best = np.full(P.shape[:3], 9e9)
    rad = np.zeros(P.shape[:3])
    for q, rr in zip(c, r):
        d = np.linalg.norm(P - q, axis=-1) / rr
        m = d < best
        best[m] = d[m]
        rad[m] = rr
    return best, rad

# x, y, z(relative). An informal upright: roots flare, trunk leans right, sweeps back left.
TRUNK = [(21, -1, 0), (22.5, 4, 0.5), (27, 9, 1.5), (28, 14, 0.5), (23.5, 19, -1), (20.5, 24, -0.5), (22.5, 28.4, 0.5), (24, 31, 0)]
ROOTS = [[(21, 2.5, 0), (17.5, .8, 1), (14.5, -.6, 2.5)], [(21.5, 2.5, 0), (25, .7, -2), (28, -.8, -4)],
         [(21, 2.2, 0), (22.5, .8, 3.5), (23, -.8, 6)], [(21, 2.2, 0), (19, .6, -3), (17, -.8, -5)]]
BRANCHES = [  # curve, start radius
    ([(27.6, 11.5, 1), (32, 13, 2.5), (36, 13.2, 4), (38, 14.4, 4.5)], 1.7),        # long low right
    ([(24.5, 18, -.7), (19, 18.6, 2), (13, 17.6, 3), (7.5, 18.8, 2.5)], 1.6),       # long left
    ([(27.8, 14.5, .4), (27, 17, -4.5), (27.5, 18.4, -8.5), (28, 20, -11)], 1.4),   # back
    ([(21.3, 22, -.8), (25, 23.4, 3), (30, 24, 5.5), (34, 25.4, 6)], 1.3),          # upper right front
    ([(20.6, 25, -.4), (16.5, 27, -3), (13, 27.8, -4.5), (10.5, 29, -5)], 1.1),     # upper left back
    ([(23.5, 19, -1), (22.5, 19.5, 4), (21, 19.6, 8), (20, 21, 11)], 1.2),          # front
]
PADS = [  # centre, radii (x, up, z); flat below, domed above
    ((37, 15, 4.5), (7.2, 5.0, 6.6)), ((10, 19, 2.5), (7.8, 5.2, 7.2)), ((28, 20.5, -11), (7.6, 4.8, 6.6)),
    ((33.5, 26, 5.5), (7.4, 5.0, 6.6)), ((11.5, 29.4, -5), (6.8, 4.6, 6.2)), ((20, 21.4, 11.5), (6.8, 4.4, 5.8)),
    ((23.5, 31.2, 0), (9.0, 5.8, 8.0)),
]

def smooth_noise(seed, cell):
    rng = np.random.default_rng(seed)
    g = rng.random((D // cell + 3, H // cell + 3, W // cell + 3))
    f = P[..., ::-1] / cell
    i = f.astype(int)
    t = f - i
    t = t * t * (3 - 2 * t)
    v = 0
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                w = abs(1 - a - t[..., 0]) * abs(1 - b - t[..., 1]) * abs(1 - c - t[..., 2])
                v = v + w * g[i[..., 0] + a, i[..., 1] + b, i[..., 2] + c]
    return v

def lerp(a, b, t):
    t = np.clip(t, 0, 1)[..., None]
    return a + (b - a) * t

def build():
    rng = np.random.default_rng(5)
    wood = np.full(P.shape[:3], 9e9)
    rad = np.ones(P.shape[:3])
    def add(d, r):
        m = d < wood
        wood[m], rad[m] = d[m], r[m]
    add(*tube(TRUNK, 3.9, 1.35, .75))
    for r in ROOTS:
        add(*tube(r, 1.9, .9))
    for pts, r in BRANCHES:
        add(*tube(pts, r, .85))
    twigs = []
    for (c, r) in PADS:  # fine ramification inside each pad: the winter silhouette
        c, r = np.array(c), np.array(r)
        n = 7 if r[0] < 8.5 else 9
        for k in range(n):
            a = 2 * np.pi * (k + .3 * rng.random()) / n
            e = c + np.array([np.cos(a) * r[0] * .78, r[1] * (.1 + .35 * rng.random()), np.sin(a) * r[2] * .78])
            m = (c + e) / 2 + np.array([0, -.4, 0])
            twigs.append([c - [0, .8, 0], m, e])
        twigs.append([c - [0, .8, 0], c + [.4, r[1] * .4, .3], c + [-.3, r[1] * .55, 0]])
    limb = wood < 1
    for t in twigs:
        add(*tube(t, .8, .62))
    solid = wood < 1

    # Foliage: domed pads broken into lumps so the outline reads as clusters, not eggs.
    n1, n2 = smooth_noise(3, 4), smooth_noise(8, 3)
    pad = np.full(P.shape[:3], 9e9)
    height = np.zeros(P.shape[:3])
    for (c, r) in PADS:
        c, r = np.array(c) + C, np.array(r)
        lumps = [(c, r * [.84, .92, .84])]
        n = 7
        for k in range(n):
            a = 2 * np.pi * (k + .35 * rng.random()) / n
            lumps.append((c + np.array([np.cos(a) * r[0] * .62, r[1] * (-.02 + .42 * rng.random()), np.sin(a) * r[2] * .62]), r * (.38 + .12 * rng.random()) * [1, 1.35, 1]))
        for lc, lr in lumps:
            q = (P - lc) / lr
            q[..., 1] = np.where(q[..., 1] < 0, q[..., 1] * 2.4, q[..., 1])
            d = np.linalg.norm(q, axis=-1) + (n1 - .5) * .34
            m = d < pad
            pad[m] = d[m]
            height[m] = ((P[..., 1] - (c[1] - 1.5)) / (r[1] + 1.8))[m]
    leaf = pad < 1

    out = np.zeros((4, D, H, W, 4))
    bark = lerp(BARK_D, BARK_L, .15 + 1.1 * n2 * n1 + .25 * (P[..., 1] / H))
    inner = lerp(WOOD_D, WOOD_L, .5 + .5 * np.cos(wood * rad * 3.2))
    from scipy.ndimage import binary_erosion
    heart = (wood * rad < rad - 1.15) & binary_erosion(solid, np.ones((3, 3, 3)), border_value=1)
    wcol = np.where(heart[..., None], inner, bark)
    for si, s in enumerate(SEASONS):
        rgb, a = np.zeros(P.shape), np.zeros(P.shape[:3])
        if s != "winter":
            u, b, t, acc = LEAF[s]
            thin = 1.0 if s != "autumn" else .97
            L = pad < thin
            h = height + (n2 - .5) * .5
            col = lerp(u, b, h * 2.6)
            col = np.where((h > .42)[..., None], lerp(b, t, (h - .42) * 2.1), col)
            tip = (n1 > .60) & (h > .5)
            col = np.where(tip[..., None], lerp(t, acc, (n1 - .60) * 6), col)
            depth = np.clip((1 - pad) * 1.6, 0, 1)  # interiors go dark: the cut face shows it
            col = lerp(col, u * .82, (depth - .25) * 1.1)
            rgb[L], a[L] = col[L], 1
        shown = solid if s == "winter" else (limb & ~(L & (pad > .5) & (height > .2))) | (solid & L & (pad < .72))
        rgb[shown], a[shown] = wcol[shown], 1
        if s == "winter":
            # Snow settles on any wood facing the sky, deeper on wide surfaces.
            open_sky = np.ones(P.shape[:3], bool)
            occ = solid.copy()
            for y in range(H - 2, 0, -1):
                on = solid[:, y] & ~solid[:, y + 1]
                on &= (P[:, y, :, 1] > 9)
                for k in (1, 2):
                    if y + k < H:
                        put = on & ~occ[:, y + k]
                        if k == 2:
                            put &= n1[:, y] > .5
                        rgb[:, y + k][put] = lerp(SNOW_D, SNOW_L, np.full(put.shape, .35 + .5 * (k - 1)) + .4 * n2[:, y])[put]
                        a[:, y + k][put] = 1
        # Drop anything not connected to the seed, so every cell has a path to grow along.
        from scipy.ndimage import label
        lab, _ = label(a > .5, np.ones((3, 3, 3)))
        keep = lab == lab[SEED]
        assert a[SEED] == 1
        a *= keep
        rgb *= a[..., None]
        out[si, ..., :3], out[si, ..., 3] = np.clip(rgb, 0, 1), a
    # Leave a clear border so growth never leans on the edge of the grid.
    for ax, n in ((1, D), (3, W)):
        for i in (0, n - 1):
            assert out[..., 3].take(i, axis=ax).max() == 0, (ax, i)
    assert out[:, :, H - 1, :, 3].max() == 0
    return out.astype(np.float32)

def signals(target):
    """What the private channels should come to agree on: (season, z, y, x, 10).
    0-2 position from the seed; 3-8 the same position as waves 16 cells long, which makes fine detail easy to read off;
    9 distance to the tree's surface, negative inside. All smooth, so a cell can work its own out from its neighbours."""
    from scipy.ndimage import distance_transform_edt as edt
    p = np.stack([Z - SEED[0], Y - SEED[1], X - SEED[2]], -1).astype(np.float32); w = 2 * np.pi / 16
    base = np.concatenate([p / 22, np.sin(p * w), np.cos(p * w)], -1); out = []
    for s in target[..., 3] > 0:
        d = np.where(s, .5 - edt(s), edt(~s) - .5); out.append(np.concatenate([base, np.clip(d / 6, -1, 1)[..., None]], -1))
    return np.stack(out).astype(np.float32)

if __name__ == "__main__":
    from preview import render
    from PIL import Image
    t = build()
    np.save("runs/target.npy", t)
    for s, v in zip(SEASONS, t):
        print(s, int(v[..., 3].sum()))
    rows = [np.hstack([render(v, yaw) for v in t]) for yaw in (.5, 2.6)]
    Image.fromarray(np.vstack(rows)).save("runs/target.png")
