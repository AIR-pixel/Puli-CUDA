"""Local web UI + SSE API for Loyal Puli 30B.

Usage:  venv-puli\\Scripts\\python.exe puli_app\\server.py [--port 8765] [--ctx 16384]
The model is loaded once and stays in VRAM; one generation at a time.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from engine import MODEL_CREDIT, PuliEngine  # noqa: E402

STATIC = HERE / 'static'
SPECIAL_RE = re.compile(r'<\|[^|>]{1,40}\|>')
SEP = ' to=user<|message|>'

ENGINE: PuliEngine | None = None
LOCK = threading.Lock()
START_TIME = time.time()


def split_channels(raw: str) -> tuple[str, str]:
    if SEP in raw:
        head, ans = raw.split(SEP, 1)
    else:
        head, ans = raw, ''
    reason = head
    for marker in (' to=self<|message|>', '<|start|>assistant', ' to=self'):
        reason = reason.replace(marker, '')
    reason = SPECIAL_RE.sub('', reason).strip()
    ans = SPECIAL_RE.sub('', ans)
    return reason, ans.lstrip('\n')


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.0'

    def log_message(self, fmt, *args):
        pass

    def _send(self, code: int, ctype: str, body: bytes):
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj):
        self._send(code, 'application/json; charset=utf-8', json.dumps(obj, ensure_ascii=False).encode())

    def do_GET(self):
        path = self.path.split('?', 1)[0]
        if path in ('/', '/index.html'):
            self._send(200, 'text/html; charset=utf-8', (STATIC / 'index.html').read_bytes())
        elif path == '/api/status':
            self._json(200, {
                'ready': ENGINE is not None,
                'busy': LOCK.locked(),
                'graph': bool(ENGINE and ENGINE.graph_ok),
                'ctx': ENGINE.cap if ENGINE else 0,
                'adaptive': bool(ENGINE and ENGINE.adaptive),
                'tiers': ENGINE.tiers if ENGINE else [],
                'uptime': round(time.time() - START_TIME, 1),
            })
        else:
            self._send(404, 'text/plain; charset=utf-8', b'not found')

    def do_POST(self):
        path = self.path.split('?', 1)[0]
        if path != '/api/chat':
            self._send(404, 'text/plain; charset=utf-8', b'not found')
            return
        try:
            n = int(self.headers.get('Content-Length', '0') or 0)
            req = json.loads(self.rfile.read(n).decode('utf-8') or '{}')
            self._chat(req)
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            pass
        except Exception as exc:
            traceback.print_exc()
            try:
                self._json(500, {'error': f'{type(exc).__name__}: {exc}'})
            except Exception:
                pass

    # ------------------------------------------------------------------ chat
    def _chat(self, req):
        messages = req.get('messages') or []
        clean = []
        for m in messages:
            if m.get('role') in ('user', 'assistant') and isinstance(m.get('content'), str) and m['content'].strip():
                clean.append({'role': m['role'], 'content': m['content']})
        if not clean or clean[-1]['role'] != 'user':
            self._json(400, {'error': '最后一条消息必须是用户消息'})
            return
        strength = req.get('strength', 'low')
        if strength not in ('low', 'medium', 'high', 'xhigh'):
            strength = 'low'
        try:
            max_tokens = max(16, min(int(req.get('max_tokens', 2048)), ENGINE.cap))
            context_limit = int(req.get('context_limit', 0))
            temperature = float(req.get('temperature', 0.0))
            temperature = max(0.0, min(temperature, 1.5))
        except Exception:
            self._json(400, {'error': '参数格式错误'})
            return
        loop_guard = bool(req.get('loop_guard', True))
        session = req.get('session')
        if not isinstance(session, str) or len(session) > 128:
            session = None

        if not LOCK.acquire(blocking=False):
            self._json(409, {'error': '模型正在生成另一条回复，请稍候'})
            return
        stop_flag = threading.Event()
        streaming = False
        try:
            def emit(obj):
                nonlocal streaming
                if not streaming:
                    self.send_response(200)
                    self.send_header('Content-Type', 'text/event-stream; charset=utf-8')
                    self.send_header('X-Model-Credit', MODEL_CREDIT)
                    self.send_header('Cache-Control', 'no-store')
                    self.send_header('X-Accel-Buffering', 'no')
                    self.end_headers()
                    streaming = True
                self.wfile.write(b'data: ' + json.dumps(obj, ensure_ascii=False).encode('utf-8') + b'\n\n')
                self.wfile.flush()

            ids: list[int] = []
            last_emit = 0.0
            last_text = ('', '')

            def progress(done, total):
                emit({'type': 'prefill', 'processed': done, 'total': total})

            def send_text():
                nonlocal last_emit, last_text
                raw = ENGINE.tok.decode(ids, skip_special_tokens=False)
                r, a = split_channels(raw)
                if (r, a) != last_text:
                    last_emit = time.perf_counter()
                    last_text = (r, a)
                    emit({'type': 'text', 'reasoning': r, 'answer': a})

            def rewind(cut):
                del ids[cut:]
                send_text()

            gen = ENGINE.generate(clean, max_new_tokens=max_tokens, strength=strength,
                                  temperature=temperature, loop_guard=loop_guard, stop_flag=stop_flag,
                                  context_limit=context_limit, session=session, progress=progress, rewind=rewind)
            for item in gen:
                if isinstance(item, dict):
                    send_text()  # Fast decoding can leave the final token inside the throttle interval.
                    stats = {k: v for k, v in item.items() if k != 'type'}
                    reason = 'length' if stats['tokens'] >= stats['budget'] else 'stop'
                    emit({'type': 'done', 'stats': stats, 'stop_reason': reason})
                    break
                ids.append(item)
                if time.perf_counter() - last_emit > 0.04 or len(ids) <= 2:
                    send_text()
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            stop_flag.set()
        except Exception as exc:
            if not isinstance(exc, ValueError):
                traceback.print_exc()
            if streaming:
                emit({'type': 'error', 'error': str(exc)})
            else:
                self._json(400 if isinstance(exc, ValueError) else 500, {'error': str(exc)})
        finally:
            stop_flag.set()
            LOCK.release()


def main():
    global ENGINE
    ap = argparse.ArgumentParser(description='Puli 30B local web UI')
    ap.add_argument('--port', type=int, default=int(os.environ.get('PULI_PORT', 8765)))
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--ctx', type=int, default=os.environ.get('PULI_CTX'), help='maximum context (adaptive 65536, legacy 8192)')
    ap.add_argument('--legacy', action='store_true', help='use the original packed backend and full-size KV')
    ap.add_argument('--eager', action='store_true', help='disable CUDA graph (debug)')
    ap.add_argument('--no-browser', action='store_true')
    args = ap.parse_args()

    print('[server] loading Loyal Puli 30B ...', flush=True)
    ENGINE = PuliEngine(ctx=args.ctx, use_graph=not args.eager, legacy=args.legacy)

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    srv.daemon_threads = True
    url = f'http://{args.host}:{args.port}/'
    print(f'[server] ready: {url}  (Ctrl+C to quit)', flush=True)
    if not args.no_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print('\n[server] bye', flush=True)
    finally:
        srv.server_close()


if __name__ == '__main__':
    main()
