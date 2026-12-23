"""Small CPU voxel renderer for judging targets and training samples."""
import numpy as np
from scipy.ndimage import gaussian_filter

def render(v, yaw=.5, pitch=.28, scale=9, bg=(196, 208, 214)):
    D, H, W, _ = v.shape
    a = np.clip(v[..., 3], 0, 1)
    z, y, x = np.nonzero(a > .1)
    size = int(W * scale * 1.12)
    img = np.ones((int(H * scale * 1.3), size, 3)) * np.array(bg) / 255
    zb = np.full(img.shape[:2], -9e9)
    if len(z) == 0:
        return (img * 255).astype(np.uint8)
    occ = gaussian_filter(a, 1.6)
    wide = gaussian_filter(a, 4)
    p = np.stack([x - W / 2, y - H / 2, z - D / 2], -1)
    cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    R = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    R = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]]) @ R
    q = p @ R.T
    sun = np.array([-.45, .75, .5]) @ R  # light fixed to the camera
    lit = np.ones(len(z))
    for k in np.arange(1.8, 26, 1.0):
        s = np.round(np.stack([z, y, x], -1) + sun[::-1] * k).astype(int)
        ok = ((s >= 0) & (s < [D, H, W])).all(-1)
        s = np.clip(s, 0, [D - 1, H - 1, W - 1])
        lit *= 1 - .8 * a[s[:, 0], s[:, 1], s[:, 2]] * ok
    ao = np.clip(1.25 - occ[z, y, x] * .75 - wide[z, y, x] * .9, .18, 1)
    col = v[z, y, x, :3].clip(0, 1) ** 2.2
    faces = [((0, 1, 0), 1.0), ((1, 0, 0), .55), ((-1, 0, 0), .7), ((0, 0, 1), .8), ((0, 0, -1), .5)]
    g = np.linspace(-.5, .5, int(scale * 1.5))
    gu, gv = [t.ravel() for t in np.meshgrid(g, g)]
    for n, _ in faces:
        n = np.array(n, float)
        nr = R @ n
        if nr[2] <= 0:
            continue
        nb = np.stack([z, y, x], -1) + n[::-1].astype(int)
        ok = ((nb >= 0) & (nb < [D, H, W])).all(-1)
        nb = np.clip(nb, 0, [D - 1, H - 1, W - 1])
        vis = ~(ok & (a[nb[:, 0], nb[:, 1], nb[:, 2]] > .1))
        t1 = np.roll(n, 1); t2 = np.cross(n, t1)
        nl = max(0, n @ sun)
        sh = col * (ao[:, None] * np.array([.42, .5, .6]) + (nl * lit)[:, None] * np.array([1.5, 1.35, 1.15]))
        off = (n * .5 + gu[:, None] * t1 + gv[:, None] * t2) @ R.T
        for i in np.nonzero(vis)[0]:
            s = q[i] + off
            px = (s[:, 0] * scale + img.shape[1] / 2).astype(int)
            py = (img.shape[0] * .47 - s[:, 1] * scale).astype(int)
            m = (px >= 0) & (px < img.shape[1]) & (py >= 0) & (py < img.shape[0])
            px, py, d = px[m], py[m], s[m, 2]
            m = d > zb[py, px]
            zb[py[m], px[m]] = d[m]
            img[py[m], px[m]] = sh[i] ** (1 / 2.2)
    return (img.clip(0, 1) * 255).astype(np.uint8)
