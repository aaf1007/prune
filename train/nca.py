"""The cell: a 3D neural cellular automaton in MLX.

Every voxel holds 16 numbers (RGBA + 12 private channels). One step:
  look at the 3x3x3 neighbourhood through 5 fixed filters
  -> one hidden layer, shared by every voxel -> a small change to those 16 numbers.

There are two implementations of the same step:
  rollout()   runs whole batches of full grids forward, fast, and records which cells computed;
  NCA.step()  is differentiable and only touches those cells.
Cells with no living neighbour hold zeros and compute nothing, so the second is exact, not an approximation.
Masking training to a region around the target would be cheaper still, but the network then learns to read the
shape off the mask's edge and floods the grid once the mask is gone.
"""
import numpy as np
import mlx.core as mx
import mlx.nn as nn

CH, HID, SEASONS, FILTERS = 16, 192, 4, 5
W, H, D = 48, 40, 40
CELLS = W * H * D

# Filters: identity, d/dx, d/dy, d/dz (Sobel), blur - identity. pcg() is the same hash the page's shader uses.
HEADER = f"""
constant int GW = {W}, GH = {H}, GD = {D}, CELLS = {CELLS}, HID = {HID};
""" + """
constant float S[3] = {.25f, .5f, .25f};
constant float G[3] = {-.5f, 0.f, .5f};
inline void weights(int k, thread float* w) {
  int a = k / 9, b = (k / 3) % 3, c = k % 3;
  w[0] = k == 13 ? 1.f : 0.f;
  w[1] = S[a] * S[b] * G[c];
  w[2] = S[a] * G[b] * S[c];
  w[3] = G[a] * S[b] * S[c];
  w[4] = S[a] * S[b] * S[c] - w[0];
}
inline uint pcg(uint v) { uint s = v * 747796405u + 2891336453u; uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u; return (w >> 22u) ^ w; }
inline bool near(device const float* a, uint base, int X, int Y, int Z) {
  for (int c = max(Z - 1, 0); c <= min(Z + 1, GD - 1); c++) for (int b = max(Y - 1, 0); b <= min(Y + 1, GH - 1); b++) { uint r = base + (c * GH + b) * GW;
    for (int x = max(X - 1, 0); x <= min(X + 1, GW - 1); x++) if (a[r + x] > .1f) return true; }
  return false;
}
"""
def kernel(name, ins, outs, src):
    return mx.fast.metal_kernel(name, ins, outs, header=HEADER, source=src, compile_options={"math_mode": "fast"})

_step = kernel("dense_step", ["x", "a", "w1", "bias", "w2", "tick"], ["y", "ay", "go"], """
  int n = thread_position_in_grid.x; uint b = thread_position_in_grid.y, base = b * CELLS, id = base + n;
  int X = n % GW, Y = (n / GW) % GH, Z = n / (GW * GH);
  device float4* o = (device float4*)(y + id * 16); device const float4* me = (device const float4*)(x + id * 16);
  bool pre = near(a, base, X, Y, Z); go[id] = 0;
  for (int c = 0; c < 4; c++) o[c] = pre ? me[c] : float4(0);
  ay[id] = pre ? a[id] : 0;
  if (!pre || (pcg(id + pcg(tick)) & 1u) == 0u) return;
  go[id] = 1;
  float4 p[20] = {};
  for (int k = 0; k < 27; k++) {
    int i = X + k % 3 - 1, j = Y + (k / 3) % 3 - 1, l = Z + k / 9 - 1;
    if (i < 0 || j < 0 || l < 0 || i >= GW || j >= GH || l >= GD) continue;
    float w[5]; weights(k, w); device const float4* s = (device const float4*)(x + (base + (l * GH + j) * GW + i) * 16);
    for (int q = 0; q < 4; q++) { float4 v = s[q]; for (int f = 0; f < 5; f++) p[f * 4 + q] += w[f] * v; }
  }
  float4 d[4] = {};
  device const float4* A = (device const float4*)w1; device const float4* B4 = (device const float4*)w2;
  for (int r = 0; r < HID; r++) {
    float h = bias[b * HID + r]; for (int j = 0; j < 20; j++) h += dot(A[r * 20 + j], p[j]);
    if (h > 0) for (int q = 0; q < 4; q++) d[q] += h * B4[r * 4 + q];
  }
  for (int c = 0; c < 4; c++) o[c] += d[c];
  ay[id] = o[0].w;
""")
_keep = kernel("dense_mask", ["x", "a"], ["y", "ay"], """
  int n = thread_position_in_grid.x; uint b = thread_position_in_grid.y, base = b * CELLS, id = base + n;
  bool on = near(a, base, n % GW, (n / GW) % GH, n / (GW * GH));
  device float4* o = (device float4*)(y + id * 16); device const float4* s = (device const float4*)(x + id * 16);
  for (int c = 0; c < 4; c++) o[c] = on ? s[c] : float4(0);
  ay[id] = on ? a[id] : 0;
""")
# The differentiable pass: only cells that update at a step are perceived and run through the network.
_look = kernel("perceive", ["go", "x", "nb"], ["p"], """
  uint m = thread_position_in_grid.x, n = go[m];
  float4 acc[20] = {};
  for (int k = 0; k < 27; k++) {
    int j = nb[n * 27 + k]; if (j < 0) continue;
    float w[5]; weights(k, w); device const float4* s = (device const float4*)(x + j * 16);
    for (int c = 0; c < 4; c++) { float4 v = s[c]; for (int f = 0; f < 5; f++) acc[f * 4 + c] += w[f] * v; }
  }
  device float4* o = (device float4*)(p + m * 80); for (int i = 0; i < 20; i++) o[i] = acc[i];
""")
_adj = kernel("perceive_adjoint", ["slot", "g", "nb"], ["dx"], """
  uint n = thread_position_in_grid.x;
  float4 acc[4] = {};
  for (int k = 0; k < 27; k++) {
    int j = nb[n * 27 + 26 - k]; if (j < 0) continue;  // the cell that sees us at offset k
    int m = slot[j]; if (m < 0) continue;              // and whether it was looking at this step
    float w[5]; weights(k, w); device const float4* s = (device const float4*)(g + m * 80);
    for (int f = 0; f < 5; f++) for (int c = 0; c < 4; c++) acc[c] += w[f] * s[f * 4 + c];
  }
  device float4* o = (device float4*)(dx + n * 16); for (int c = 0; c < 4; c++) o[c] = acc[c];
""")
_mask = kernel("flat_alive", ["x", "nb"], ["m"], """
  uint n = thread_position_in_grid.x; m[n] = 0;
  for (int k = 0; k < 27; k++) { int j = nb[n * 27 + k]; if (j >= 0 && x[j * 16 + 3] > .1f) { m[n] = 1; break; } }
""")
def _flat(k, ins, N, ch):
    return k(inputs=ins, grid=(N, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(N, ch)], output_dtypes=[mx.float32])[0]

@mx.custom_function
def perceive(x, go, slot, nb):
    return _flat(_look, [go, x, nb], go.shape[0], CH * FILTERS)

@perceive.vjp
def _perceive_vjp(primals, g, out):
    x, go, slot, nb = primals
    return _flat(_adj, [slot, g, nb], x.shape[0], CH), mx.zeros_like(go), mx.zeros_like(slot), mx.zeros_like(nb)

def alive(x, nb):
    return mx.stop_gradient(_flat(_mask, [mx.stop_gradient(x), nb], x.shape[0], 1))

def cell_list(seen):
    """seen: (B, CELLS) bool -> global ids (N,), sample of each (N,), neighbour table (N, 27)."""
    B = seen.shape[0]; ids = np.nonzero(seen.ravel())[0]
    b, c = np.divmod(ids, CELLS); z, r = np.divmod(c, W * H); y, x = np.divmod(r, W)
    inv = np.full((B, D + 2, H + 2, W + 2), -1, np.int32); inv[b, z + 1, y + 1, x + 1] = np.arange(len(ids))
    flat = np.ravel_multi_index((b, z + 1, y + 1, x + 1), inv.shape); inv = inv.ravel()
    off = np.array([(i * (H + 2) + j) * (W + 2) + k for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)])
    return ids, b, inv[flat[:, None] + off[None]]

class NCA(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(CH * FILTERS + SEASONS, HID)
        self.l2 = nn.Linear(HID, CH, bias=False)
        self.l2.weight = mx.zeros_like(self.l2.weight)

    def bias(self, season):  # the season is the same for every cell of a tree, so it folds into the bias
        return season @ self.l1.weight[:, CH * FILTERS:].T + self.l1.bias

    def flat(self):
        """All the numbers in the order the page's shader reads them: input matrix, output matrix, bias, seasons."""
        W1, b, W2 = (np.array(t, np.float32) for t in (self.l1.weight, self.l1.bias, self.l2.weight)); h = HID // 4; n = CH * FILTERS
        P = W1[:, :n].reshape(h, 4, n // 4, 4).transpose(0, 2, 3, 1)  # column-major mat4 per (hidden/4, input/4)
        O = W2.reshape(CH // 4, 4, h, 4).transpose(0, 2, 3, 1)
        return np.concatenate([P.ravel(), O.ravel(), b, W1[:, n:].T.ravel()])

    def step(self, x, bias, go, slot, nb):
        """x: (N, 16). go: (M,) cells updating now, bias: (M, HID) for each, slot: (N,) position in go or -1, nb: (N, 27)."""
        h = nn.relu(perceive(x, go, slot, nb) @ self.l1.weight[:, :CH * FILTERS].T + bias)
        x = x.at[go].add(self.l2(h))
        return x * alive(x, nb)

    def rollout(self, x, season, tick, T, stop=None, zone=None):
        """x: (B, CELLS, 16) dense. Returns the start and end states and, per step, which cells updated (B, CELLS).
        stop(cells_updated_in_last_step) can end the rollout early. zone: (B, CELLS), 0 where no cell may live."""
        B = x.shape[0]; went = []
        w1, w2, bias = mx.contiguous(self.l1.weight[:, :CH * FILTERS]), mx.contiguous(self.l2.weight.T), self.bias(season)
        run = lambda k, ins, extra=(): k(inputs=ins, grid=(CELLS, B, 1), threadgroup=(256, 1, 1), output_shapes=[(B, CELLS, CH), (B, CELLS)] + [(B, CELLS)] * len(extra), output_dtypes=[mx.float32, mx.float32, *extra])
        x, a = run(_keep, [x, x[..., 3]]); x0 = x
        for t in range(T):
            x, a, go = run(_step, [x, a, w1, bias, w2, mx.array(tick + t, mx.uint32)], (mx.uint8,))
            x, a = run(_keep, [x, a])
            if zone is not None: x, a, go = x * zone[..., None], a * zone, go * zone.astype(mx.uint8)
            went.append(go)
            if t % 4 == 3:
                mx.eval(x, a, went)
                if stop and stop(int((a > .1).sum())): break
        mx.eval(x, a, went)
        return x0, x, went
