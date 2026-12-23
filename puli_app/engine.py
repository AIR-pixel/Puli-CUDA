"""Fast local inference engine for Loyal Puli 30B on a single CUDA GPU.

One CUDA graph handles all context tiers. The legacy backend keeps the
original packed layout for comparison and lower-memory devices.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import torch

MODEL_CREDIT = 'Powered by Loyal Puli 30B by Loyal (https://loyal.ai)'
_local_model = Path(__file__).resolve().parents[1] / 'Puli'
PULI_DIR = Path(os.environ.get('PULI_DIR') or (
    _local_model if _local_model.is_dir() else Path.home() / 'Downloads' / 'Puli'
)).expanduser().resolve()
if not (PULI_DIR / 'chat.py').is_file():
    raise FileNotFoundError('Set PULI_DIR to the complete LoyalAI/Loyal-Puli-30B directory (including chat.py).')
if str(PULI_DIR) not in sys.path:
    sys.path.insert(0, str(PULI_DIR))

# Make sure Triton always finds its bundled ptxas (it fails to resolve it in
# some launched-from-background environments, which breaks kernel compilation).
try:
    import triton as _triton
    _ptxas = Path(_triton.__file__).parent / 'backends' / 'nvidia' / 'bin' / 'ptxas.exe'
    if _ptxas.is_file() and not os.environ.get('TRITON_PTXAS_PATH'):
        os.environ['TRITON_PTXAS_PATH'] = str(_ptxas)
except Exception:
    pass

import chat  # noqa: E402  (official loader from the model repo)
from streaming import Recovery  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402
from transformers.models.muse_glimmer.modeling_muse_glimmer import apply_rotary_pos_emb  # noqa: E402

STOP_TOKENS = (200001, 200008)
EOM_TOKEN = 200007
TIERS = (8192, 16384, 32768, 65536)


class PuliEngine:
    def __init__(self, ctx: int | None = None, use_graph: bool = True, prefill_chunk: int | None = None,
                 verbose: bool = True, legacy: bool = False):
        self.device = 'cuda'
        self.fast_kernel = os.environ.get('PULI_FAST', '1') != '0'
        self.adaptive = not legacy and self.fast_kernel
        self.cap = int(ctx if ctx is not None else (65536 if self.adaptive else 8192))
        self.tiers = [n for n in TIERS if n < self.cap] + [self.cap] if self.adaptive else [self.cap]
        self.prefill_chunk = prefill_chunk if prefill_chunk is not None else (2048 if self.adaptive else 512)
        if not 64 <= self.cap <= 131072 or not 1 <= self.prefill_chunk <= 4096:
            raise ValueError('ctx 应在 64–131072 之间，prefill_chunk 应在 1–4096 之间')
        self._prefix = None
        self._snapshot = []
        self.verbose = verbose
        if verbose:
            print(MODEL_CREDIT, flush=True)
        self.tok = AutoTokenizer.from_pretrained(str(PULI_DIR), local_files_only=True)

        t0 = time.perf_counter()
        self.model, self.head = chat.load()
        if self.adaptive:
            import adaptive
            adaptive.repack(self.model, chat.Matrix)
            self._flash = adaptive.attend
            torch.cuda.empty_cache()
        elif self.fast_kernel:
            try:
                import fast_kernel
                import packed_ops
                fast_kernel.install(packed_ops.linear)
            except Exception as exc:
                self.fast_kernel = False
                if verbose:
                    print(f'[engine] fast kernel unavailable: {exc}', flush=True)
        self.cfg = self.model.config
        self.n_layers = self.cfg.num_hidden_layers
        self.heads = self.cfg.num_attention_heads
        self.kv_heads = self.cfg.num_key_value_heads
        self.hd = self.cfg.head_dim
        self.window = self.cfg.sliding_window
        self.layer_types = list(self.cfg.layer_types)
        self.rope_layers = list(self.cfg.layer_rope_theta)
        if self.adaptive and (self.heads, self.kv_heads, self.hd, self.window) != (32, 2, 128, 2048):
            raise ValueError('当前模型与 Puli 自适应内核不匹配，请使用 --legacy')

        dev = self.device
        # static decode inputs
        self.ids_buf = torch.zeros((1, 1), dtype=torch.long, device=dev)
        self.pos_buf = torch.zeros((1,), dtype=torch.long, device=dev)
        self._ar = None if self.adaptive else torch.arange(self.cap, device=dev)
        # A chunk is written before attention, so retain the previous window
        # plus the entire new chunk. Position IDs and RoPE stay absolute.
        self.ring = min(self.cap, self.window + self.prefill_chunk)
        self.local = [kind == 'sliding_attention' for kind in self.layer_types]

        def cache():
            return [torch.zeros((1, self.kv_heads, self.ring if self.adaptive and local else self.cap,
                                 self.hd), dtype=torch.bfloat16, device=dev) for local in self.local]
        self.kc, self.vc = cache(), cache()

        self.graph = None
        self.logits = None
        self.graph_ok = False
        if use_graph:
            try:
                self._capture()
                self.graph_ok = True
            except Exception as exc:  # fall back to eager decode
                self.graph = None
                self.logits = None
                torch.cuda.synchronize()
                if verbose:
                    print(f'[engine] CUDA graph capture failed, falling back to eager: {type(exc).__name__}: {exc}', flush=True)
        warm = float(os.environ.get('PULI_WARMUP', '2.5'))
        if self.graph_ok and warm > 0:
            # spin the GPU for a moment so clocks ramp up before the first request
            t_end = time.perf_counter() + warm
            while time.perf_counter() < t_end:
                self.graph.replay()
                torch.cuda.synchronize()
        if verbose:
            alloc = torch.cuda.memory_allocated() / 1e9
            print(f'[engine] loaded in {time.perf_counter() - t0:.1f}s, graph={"on" if self.graph_ok else "off"}, '
                  f'adaptive={self.adaptive}, ctx={self.cap}, '
                  f'alloc {alloc:.2f}GB, reserved {torch.cuda.memory_reserved() / 1e9:.2f}GB', flush=True)

    # --------------------------------------------------------------- attention
    def _attend(self, q: torch.Tensor, kb: torch.Tensor, vb: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Grouped-query attention without materialising expanded KV or copies.

        q: (1, H, m, D)  kb/vb: (1, kv, N, D)  mask: (m, N) bool.  Returns (1, H, m, D).
        """
        kv = kb.shape[1]
        H, m, D = q.shape[1], q.shape[2], q.shape[3]
        G = H // kv
        scale = D ** -0.5
        outs = []
        for h in range(kv):
            qh = q[:, h * G:(h + 1) * G]                 # (1, G, m, D)
            kh = kb[:, h].transpose(1, 2)                # (1, D, N)
            vh = vb[:, h]                                # (1, N, D)
            sc = torch.matmul(qh, kh).float() * scale    # (1, G, m, N)
            sc = sc.masked_fill(~mask[None, None], float('-inf'))
            p = torch.softmax(sc, dim=-1).to(q.dtype)
            outs.append(torch.matmul(p, vh))             # (1, G, m, D)
        return torch.cat(outs, dim=1)                    # (1, H, m, D)

    # ------------------------------------------------------------------ forward
    def _forward(self, ids: torch.Tensor, start, want_logits: bool = True):
        """One forward pass over `ids` (1, m) starting at position `start`.

        `start` is either a python int (prefill) or a 1-element CUDA tensor
        (decode, graph-safe). KV for the chunk is written into the static cache.
        """
        m = ids.shape[1]
        model = self.model
        x = model.embed_tokens(ids)
        if torch.is_tensor(start):
            position = start.view(1, 1) + torch.arange(m, device=self.device)[None]
        else:
            position = torch.arange(start, start + m, device=self.device)[None]
        cos, sin = model.rotary_emb(x, position)

        decode = torch.is_tensor(start) and m == 1
        if self.adaptive:
            ring_pos = position[0] % self.ring
        elif decode:
            j = self._ar[None, :]                                   # (1, cap)
            pos_q = position[0][:, None]                            # (1, 1)
            causal = j <= pos_q
            mask_full = causal                                      # (1, cap)
            mask_win = causal & (j >= pos_q - (self.window - 1))
        else:
            s = int(start)
            hi = s + m
            lo_full = 0
            lo_win = max(0, s - (self.window - 1))
            pos_q = position[0][:, None]                            # (m, 1)
            jj = torch.arange(hi, device=self.device)[None, :]
            causal = jj <= pos_q
            mask_full = causal[:, lo_full:hi]
            mask_win = (causal & (jj >= pos_q - (self.window - 1)))[:, lo_win:hi]

        for i, b in enumerate(model.layers):
            a = b.self_attn
            h = b.input_layernorm(x)
            q = a.q_proj(h).view(1, m, self.heads, self.hd).transpose(1, 2)
            k = a.k_proj(h).view(1, m, self.kv_heads, self.hd).transpose(1, 2)
            v = a.v_proj(h).view(1, m, self.kv_heads, self.hd)
            q = a.qk_norm(q) * a.qk_scale_factor
            k = a.qk_norm(k)
            if self.rope_layers[i]:
                q, k = apply_rotary_pos_emb(q, k, cos, sin)
            v = v.transpose(1, 2)                              # (1, kv, m, hd)
            if self.adaptive or decode:
                idx = ring_pos if self.adaptive and self.local[i] else position[0]
                self.kc[i].index_copy_(2, idx, k)
                self.vc[i].index_copy_(2, idx, v)
                kb = self.kc[i]
                vb = self.vc[i]
            else:
                self.kc[i][:, :, s:hi, :] = k
                self.vc[i][:, :, s:hi, :] = v
                lo = lo_win if self.layer_types[i] == 'sliding_attention' else lo_full
                kb = self.kc[i][:, :, lo:hi, :]
                vb = self.vc[i][:, :, lo:hi, :]
            if self.adaptive:
                o = self._flash(q, kb, vb, position, self.local[i], decode)
            else:
                o = self._attend(q, kb, vb, mask_win if self.local[i] else mask_full)
            y = o.transpose(1, 2).reshape(1, m, -1)
            x = x + b.post_attention_layernorm(a.o_proj(y * torch.sigmoid(a.gate_proj(h))))
            x = x + b.post_feedforward_layernorm(b.mlp(b.pre_feedforward_layernorm(x)))
        if not want_logits:
            return None
        return self.head(model.norm(x[:, -1:]))

    # -------------------------------------------------------------------- graph
    def _capture(self):
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side), torch.inference_mode():
            for _ in range(3):
                self.ids_buf.fill_(10)
                self.pos_buf.fill_(0)
                self._forward(self.ids_buf, self.pos_buf)
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = self._forward(self.ids_buf, self.pos_buf)
        self.graph = g
        self.logits = out
        torch.cuda.synchronize()

    def _decode(self):
        """Run one decode step for ids_buf at pos_buf; result in self.logits."""
        if self.graph is not None:
            self.graph.replay()
            return self.logits
        return self._forward(self.ids_buf, self.pos_buf)

    # ------------------------------------------------------------------ prefill
    def _save_ring(self):
        # Full-attention KV before the prompt boundary is immutable during decode.
        # Only sliding layers need a checkpoint to undo an arbitrarily long reply.
        if not self._snapshot:
            self._snapshot = [(buf, torch.empty_like(buf)) for cache in (self.kc, self.vc)
                              for buf, local in zip(cache, self.local) if local]
        for buf, copy in self._snapshot:
            copy.copy_(buf)

    def _restore_ring(self):
        for buf, copy in self._snapshot:
            buf.copy_(copy)

    def _take_prefix(self, ids, session):
        previous, self._prefix = self._prefix, None
        if not previous or not session or previous[0] != session:
            return 0
        old = previous[1]
        # Never carry an evicted tail into a shorter prompt's next checkpoint.
        if len(ids) < len(old):
            return 0
        # Always recompute at least the final token to recover prompt logits.
        same = 0
        end = min(len(old), len(ids) - 1)
        while same < end and old[same] == ids[same]:
            same += 1
        # An earlier divergence may require keys evicted from the saved ring.
        if same < 64 or max(0, same - self.window + 1) < len(old) - self.ring:
            return 0
        self._restore_ring()
        return same

    def _prefill(self, ids: list[int], offset=0, progress=None):
        P = len(ids)
        x = torch.tensor([ids[offset:]], dtype=torch.long, device=self.device)
        logits = None
        with torch.inference_mode():
            for s in range(offset, P, self.prefill_chunk):
                if progress:
                    if s > offset:
                        torch.cuda.current_stream().synchronize()
                    progress(s, P)
                part = x[:, s - offset:s - offset + self.prefill_chunk]
                need = (s + part.shape[1]) == P
                if part.shape[1] == 1 and self.graph_ok:
                    self.ids_buf.copy_(part)
                    self.pos_buf.fill_(s)
                    logits = self._decode().clone()
                else:
                    logits = self._forward(part, s, want_logits=need)
        return logits

    # ----------------------------------------------------------------- sampling
    def _sample(self, logits, temperature: float, top_k: int, top_p: float, ban: list[int], force=None) -> int:
        if force is not None:
            return int(force)
        if temperature <= 0 and not ban:
            return int(logits[0, 0].argmax())
        scores = logits[0, 0].float().clone()
        if ban:
            scores[ban] = -float('inf')
        if temperature <= 0:
            return int(scores.argmax())
        probs = torch.softmax(scores / temperature, dim=-1)
        if top_k and top_k < probs.numel():
            kth = torch.topk(probs, top_k).values[-1]
            probs = torch.where(probs < kth, torch.zeros_like(probs), probs)
        if 0 < top_p < 1:
            sorted_p, idx = torch.sort(probs, descending=True)
            cum = torch.cumsum(sorted_p, dim=-1)
            keep = cum - sorted_p <= top_p
            keep[0] = True
            probs = torch.zeros_like(probs).scatter_(0, idx, torch.where(keep, sorted_p, torch.zeros_like(sorted_p)))
        probs = probs / probs.sum()
        return int(torch.multinomial(probs, 1))

    # --------------------------------------------------------------- public API
    def count_tokens(self, messages, strength: str = 'low') -> int:
        ids = self.tok.apply_chat_template(messages, tokenize=True, return_dict=False,
                                           reasoning_strength=strength, add_generation_prompt=True)
        return len(ids)

    def generate(self, messages, max_new_tokens: int = 1024, strength: str = 'low',
                 temperature: float = 0.0, top_k: int = 64, top_p: float = 0.95,
                 loop_guard: bool = True, stop_flag=None, context_limit=0, session=None,
                 progress=None, rewind=None):
        """Yield generated token ids; the last yielded item is a stats dict."""
        prompt_ids = self.tok.apply_chat_template(
            messages, tokenize=True, return_dict=False,
            reasoning_strength=strength, add_generation_prompt=True)
        P = len(prompt_ids)
        if context_limit and context_limit not in self.tiers:
            raise ValueError('所选上下文档位不可用，请切换到自动')
        limit = context_limit or self.cap
        if P >= limit:
            raise ValueError(f'输入已有 {P} token，超过 {limit} 档可用空间，请调大档位或缩短对话')
        max_new_tokens = min(int(max_new_tokens), limit - P)
        tier = context_limit or next(n for n in self.tiers if n >= P + max_new_tokens)

        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        cached = self._take_prefix(prompt_ids, session)
        logits = self._prefill(prompt_ids, cached, progress)
        if self.adaptive and (loop_guard or session):
            self._save_ring()
            if session:
                self._prefix = (session, prompt_ids)
        prompt_logits = logits
        torch.cuda.synchronize()
        t_prefill = time.perf_counter() - t0

        y: list[int] = []
        cur_pos = P
        ctrl = Recovery() if loop_guard else None
        ban: list[int] = []
        force = None
        first_token_t = None
        repairs = 0
        loop_stopped = False
        try:
            while len(y) < max_new_tokens:
                if stop_flag is not None and stop_flag.is_set():
                    break
                token = self._sample(logits, temperature, top_k, top_p, ban, force)
                force = None
                if token in STOP_TOKENS:
                    break
                y.append(token)
                if first_token_t is None:
                    first_token_t = time.perf_counter() - t0
                yield token
                ban = []
                if ctrl is not None:
                    try:
                        ev = ctrl.feed(token)
                    except Exception:
                        loop_stopped = True
                        break
                    if ev is not None:
                        cut, ban, transition = ev
                        repairs += 1
                        del y[cut:]
                        if rewind:
                            rewind(cut)
                        if self.adaptive:
                            self._restore_ring()
                            logits = self._prefill(prompt_ids + y, P, progress) if y else prompt_logits
                        else:
                            logits = self._prefill(prompt_ids + y)
                        cur_pos = P + len(y)
                        force = EOM_TOKEN if transition else None
                        continue
                if len(y) >= max_new_tokens:
                    break
                self.ids_buf[0, 0] = token
                self.pos_buf[0] = cur_pos
                logits = self._decode()
                cur_pos += 1
        finally:
            if stop_flag is not None and stop_flag.is_set():
                torch.cuda.current_stream().synchronize()
        t_end = time.perf_counter()
        n_dec = max(len(y) - 1, 0)
        yield {
            'type': 'stats',
            'credit': MODEL_CREDIT,
            'prompt_tokens': P,
            'cached_tokens': cached,
            'context_tier': tier,
            'budget': max_new_tokens,
            'tokens': len(y),
            'prefill_s': round(t_prefill, 3),
            'prefill_tps': round((P - cached) / max(t_prefill, 1e-6), 1),
            'decode_tps': round(n_dec / max(t_end - t0 - (first_token_t or 0), 1e-6), 1) if n_dec else 0.0,
            'total_s': round(t_end - t0, 2),
            'first_token_s': round(first_token_t or 0, 3),
            'repairs': repairs,
            'loop_stopped': loop_stopped,
            'graph': self.graph_ok,
            'vram_gb': round(torch.cuda.max_memory_allocated() / 1e9, 2),
        }
