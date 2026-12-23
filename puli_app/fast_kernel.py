"""Faster decode-time matvec for the packed ternary weights (Triton, CUDA).

Same arithmetic as packed_ops._mv, but the per-weight cost is cut down:
  * the 5 trits of a byte are decoded through a 1280-float lookup table
    instead of runtime integer division / nested selects;
  * scale (one per 128 weights) is computed once per 128-column block
    instead of once per weight;
  * gain is read as two scalars per block instead of a load per weight.

Only used for the single-token decode path (x.numel() == k). Prefill and the
4-bit output head keep using the official packed_ops.linear.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _mv_ternary(X, Q, S, G, R, TRIT, Y, K: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, 128)
    ref = tl.load(R + row).to(tl.float32)
    acc = tl.zeros((128,), dtype=tl.float32)
    rowK = row * K
    nb = K // 128
    ng = K // 64
    for blk in range(nb):
        col = blk * 128 + lane
        i = rowK + col
        bi = i // 5
        p = i - bi * 5
        b = tl.load(Q + bi).to(tl.int32)
        code = tl.load(S + row * nb + blk).to(tl.float32)
        s = tl.exp2((code - 128.0) / 24.0) * ref
        g_lo = tl.load(G + row * ng + blk * 2).to(tl.int32)
        g_hi = tl.load(G + row * ng + blk * 2 + 1).to(tl.int32)
        gb = tl.where(lane < 64, g_lo, g_hi)
        gval = (gb >> (((lane >> 4) & 3) * 2)) & 3
        z = tl.load(TRIT + b * 5 + p).to(tl.float32)
        a = tl.where(gval == 0, 0.62, tl.where(gval == 1, 0.86, tl.where(gval == 2, 1.12, 1.48)))
        xv = tl.load(X + col).to(tl.float32)
        acc += (z * a) * (s * xv)
    tl.store(Y + row, tl.sum(acc, axis=0))


def _build_trit_table(device='cuda') -> torch.Tensor:
    t = torch.zeros((256, 5), dtype=torch.float32)
    for b in range(256):
        for p in range(5):
            t[b, p] = (b // (3 ** p)) % 3 - 1
    return t.reshape(-1).to(device).contiguous()


_TABLE = None


def fast_linear(x, q, s, g, r, *, orig=None):
    """Drop-in replacement for packed_ops.linear on the decode path."""
    global _TABLE
    if orig is None or q.dtype == torch.int8 or g is None or x.numel() != x.shape[-1] or x.dim() != 3 or x.shape[1] != 1:
        return orig(x, q, s, g, r)
    if _TABLE is None or _TABLE.device != x.device:
        _TABLE = _build_trit_table(x.device)
    m = s.size(0)
    k = x.shape[-1]
    y = x.new_empty((*x.shape[:-1], m))
    _mv_ternary[(m,)](x.contiguous(), q.contiguous(), s.contiguous(), g.contiguous(), r.contiguous(), _TABLE, y, k, num_warps=4)
    return y


def install(orig):
    import packed_ops
    packed_ops.linear = lambda x, q, s, g, r: fast_linear(x, q, s, g, r, orig=orig)
