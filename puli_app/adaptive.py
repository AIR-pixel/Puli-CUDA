"""Puli-specific packed projections and causal grouped-query attention on CUDA."""
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from codec import rot
from fast_kernel import _build_trit_table


@triton.jit
def _recode(Q, T, O):
    # Each word holds 16 signed trits: -1 -> 11, 0 -> 00, +1 -> 01.
    i = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    b = tl.load(Q + i // 5).to(tl.int32)
    z = tl.load(T + b * 5 + i % 5).to(tl.int32)
    code = (z & 3) << (2 * (i % 16))
    words = tl.sum(tl.reshape(code, (64, 16)), 1)
    tl.store(O + tl.program_id(0) * 64 + tl.arange(0, 64), words)


@triton.jit
def _factor(S, G, i, ref, valid):
    # i indexes groups of 16 weights.
    code = tl.load(S + i // 8, valid, 0).to(tl.float32)
    g = (tl.load(G + i // 4, valid, 0).to(tl.int32) >> ((i % 4) * 2)) & 3
    gain = tl.where(g == 0, .62, tl.where(g == 1, .86, tl.where(g == 2, 1.12, 1.48)))
    return tl.exp2((code - 128.) / 24.) * ref * gain


@triton.jit
def _trit(word, j):
    # Sign and high exponent bit alone form -2, 0 or +2 in IEEE float32.
    return ((word << (30 - j * 2)) & -1073741824).to(tl.float32, bitcast=True)


@triton.jit
def _dense(Q, S, G, R, Y, K: tl.constexpr):
    i = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    b = tl.load(Q + i // 16).to(tl.int32)
    ref = tl.load(R + i // K).to(tl.float32)
    scale = _factor(S, G, i // 16, ref, True)
    tl.store(Y + i, _trit(b, i % 16) * .5 * scale)


@triton.jit
def _mv(X, Q, S, G, R, Y, K: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    ref = tl.load(R + row).to(tl.float32)
    lane = tl.arange(0, B)
    acc = tl.full((B,), 0., tl.float32)
    for it in range(tl.cdiv(K // 16, B)):
        col = it * B + lane
        i = row * (K // 16) + col
        valid = col < K // 16
        b = tl.load(Q + i, valid, 0).to(tl.int32)
        scale = _factor(S, G, i, ref, valid)
        dot = tl.full((B,), 0., tl.float32)
        for j in tl.static_range(16):
            x = tl.load(X + col + j * (K // 16), valid, 0.).to(tl.float32)
            dot += _trit(b, j) * x
        acc += dot * scale
    tl.store(Y + row, tl.sum(acc, 0) * .5)


class Ternary(torch.nn.Module):
    def __init__(self, matrix, table):
        super().__init__()
        self.s, self.g, self.r, self.d = matrix.s, matrix.g, matrix.r, matrix.d
        self.m, blocks = self.s.shape
        self.k = blocks * 128
        size = self.m * self.k
        if size % 1024 or matrix.q.numel() != (size + 4) // 5:
            raise ValueError('Unsupported ternary matrix shape')
        self.q = matrix.q.new_empty(size // 16, dtype=torch.int32)
        _recode[(size // 1024,)](matrix.q, table, self.q)

    def forward(self, x):
        x = rot(x.float() * self.d.float()).to(x.dtype)
        if x.numel() != self.k:
            w = x.new_empty((self.m, self.k))
            _dense[(self.m * self.k // 1024,)](self.q, self.s, self.g, self.r, w, self.k)
            return F.linear(x, w)
        y = x.new_empty((*x.shape[:-1], self.m))
        warps = 4 if self.k == 19968 else 1
        xt = x.view(-1, 16).T.contiguous()
        _mv[(self.m,)](xt, self.q, self.s, self.g, self.r, y, self.k, warps * 64, num_warps=warps)
        return y


def repack(model, matrix_type):
    table = _build_trit_table()
    for layer in model.layers:
        for name, mod in list(layer.named_modules()):
            if isinstance(mod, matrix_type) and mod.g is not None:
                layer.set_submodule(name, Ternary(mod, table))


@triton.jit(do_not_specialize=['M'])
def _flash(Q, K, V, P, O, L, C: tl.constexpr, LOCAL: tl.constexpr,
           DEC: tl.constexpr, M, ROWS: tl.constexpr):
    h = tl.program_id(0)
    tile = tl.program_id(1)
    pos = tl.load(P).to(tl.int32)
    d = tl.arange(0, 128)
    rows = tl.arange(0, ROWS)
    if DEC:
        # One group of 16 queries shares a KV head. Size the split by the
        # actual position, not the server ceiling. No graph recapture at seams.
        q = tl.load(Q + (h * 16 + rows[:, None]) * 128 + d[None, :])
        end = pos + 1
        if LOCAL:
            start = tl.maximum(0, end - 2048)
            chunk = 128
        else:
            start = 0
            chunk = tl.where(end <= 4096, 64, tl.where(end <= 8192, 128,
                    tl.where(end <= 16384, 256, tl.where(end <= 32768, 512,
                    tl.where(end <= 65536, 1024, 2048)))))
        lo = start + tile * chunk
        hi = tl.minimum(end, lo + chunk)
        stride = h * C * 128
    else:
        r = tile * ROWS + rows
        q = tl.load(Q + (h * M + r[:, None]) * 128 + d[None, :], r[:, None] < M, 0.)
        lo = tl.maximum(0, pos + tile * ROWS - 2047) if LOCAL else 0
        hi = pos + tl.minimum(M, tile * ROWS + ROWS)
        stride = h // 16 * C * 128
    mx = tl.full((ROWS,), -float('inf'), tl.float32)
    sm = tl.full((ROWS,), 0., tl.float32)
    out = tl.full((ROWS, 128), 0., tl.float32)
    for off in tl.range(lo, hi, 64):
        j = off + tl.arange(0, 64)
        ix = j % C if LOCAL else j
        a = stride + ix[:, None] * 128 + d[None, :]
        k = tl.load(K + a, j[:, None] < hi, 0.)
        v = tl.load(V + a, j[:, None] < hi, 0.)
        scores = tl.dot(q, tl.trans(k)) * 0.12751743082459868  # log2(e) / sqrt(128)
        if DEC:
            scores = tl.where(j[None, :] < hi, scores, -float('inf'))
        else:
            valid = (j[None, :] < hi) & (j[None, :] <= pos + r[:, None])
            if LOCAL:
                valid = valid & (j[None, :] > pos + r[:, None] - 2048)
            scores = tl.where(valid, scores, -float('inf'))
        nm = tl.maximum(mx, tl.max(scores, 1))
        p = tl.exp2(scores - nm[:, None])
        t = tl.exp2(mx - nm)
        sm = sm * t + tl.sum(p, 1)
        out = tl.dot(p.to(tl.bfloat16), v, out * t[:, None])
        mx = nm
    if DEC:
        idx = (h * tl.num_programs(1) + tile) * 16 + rows
        tl.store(O + idx[:, None] * 128 + d[None, :], out / tl.maximum(sm[:, None], 1.e-20))
        tl.store(L + idx, mx + tl.log2(tl.maximum(sm, 1.e-20)))
    else:
        tl.store(O + (h * M + r[:, None]) * 128 + d[None, :], out / sm[:, None], r[:, None] < M)


@triton.jit
def _merge(O, L, Y, N: tl.constexpr):
    h = tl.program_id(0)
    idx = (h // 16 * N + tl.arange(0, N)) * 16 + h % 16
    d = tl.arange(0, 128)
    log = tl.load(L + idx)
    a = tl.exp2(log - tl.max(log, 0))
    v = tl.load(O + idx[:, None] * 128 + d[None, :])
    tl.store(Y + h * 128 + d, tl.sum(a[:, None] * v, 0) / tl.sum(a, 0))


def attend(q, k, v, pos, local, decode):
    q = q.contiguous()
    y = torch.empty_like(q)
    c, m = k.shape[2], q.shape[2]
    if decode:
        n = 16 if local else 64
        o = q.new_empty((2, n, 16, 128), dtype=torch.float32)
        l = q.new_empty((2, n, 16), dtype=torch.float32)
        _flash[(2, n)](q, k, v, pos, o, l, c, local, True, m, 16, num_warps=2, num_stages=2)
        _merge[(32,)](o, l, y, n, num_warps=4)
    else:
        _flash[(32, triton.cdiv(m, 64))](q, k, v, pos, y, y, c, local, False, m, 64,
                                        num_warps=4, num_stages=2)
    return y
