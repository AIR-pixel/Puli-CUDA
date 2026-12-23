"""Paired workload for legacy vs adaptive, one fresh process per backend."""
import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import torch

from engine import MODEL_CREDIT, PuliEngine


def measure(e, messages):
    tokens = []
    started = time.perf_counter()
    for item in e.generate(messages, strength='low', temperature=0, max_new_tokens=96, session=None):
        if isinstance(item, dict):
            stats = item
            break
        last = time.perf_counter()
        if not tokens:
            first = last
        tokens.append(item)
    text = e.tok.decode(tokens, skip_special_tokens=False)
    answer = text.partition(' to=user<|message|>')[2].strip()
    if len(tokens) < 2 or stats['cached_tokens'] or stats['repairs'] or answer != 'MAPLE-734':
        raise RuntimeError(f'Unexpected sample: {stats}, final answer: {answer!r}')
    return {
        'prompt_tokens': stats['prompt_tokens'], 'output_tokens': len(tokens),
        'first_s': round(first - started, 6), 'decode_s': round(last - first, 6),
        'decode_tps': round((len(tokens) - 1) / (last - first), 3),
        'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
        'output_ids_sha256': hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
        'answer': answer,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--legacy', action='store_true')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    e = PuliEngine(ctx=8192, legacy=args.legacy, prefill_chunk=512)
    if not e.graph_ok or not e.fast_kernel or e.adaptive == args.legacy:
        raise RuntimeError('Expected CUDA Graph + fast kernel; check PULI_FAST and initialization.')
    prefix = 'The archive label for project Juniper is MAPLE-734. Remember it.\n'
    suffix = '\nWhat is the archive label for project Juniper? Reply only with the label.'
    filler = ' A visitor walked past a quiet garden near the river and looked at the trees.\n'
    ids = e.tok.encode(filler * 500, add_special_tokens=False)
    overhead = e.count_tokens([{'role': 'user', 'content': prefix + suffix}])
    text = prefix + e.tok.decode(ids[:4096 - overhead]) + suffix
    messages = [{'role': 'user', 'content': text}]
    result = {
        'credit': MODEL_CREDIT, 'gpu': torch.cuda.get_device_name(),
        'torch': str(torch.__version__), 'backend': 'legacy' if args.legacy else 'adaptive',
        'context': e.cap, 'prefill_chunk': e.prefill_chunk, 'budget': 96,
        'input_text_sha256': hashlib.sha256(text.encode()).hexdigest(),
        'warmup': measure(e, messages), 'runs': [],
    }
    for _ in range(3):
        row = measure(e, messages)
        print(json.dumps(row), flush=True)
        result['runs'].append(row)
    result['median_tps'] = statistics.median(row['decode_tps'] for row in result['runs'])
    print('median tok/s:', result['median_tps'])
    if args.out:
        with args.out.open('x', encoding='utf-8') as f:
            json.dump(result, f, indent=2)
            f.write('\n')


if __name__ == '__main__':
    main()
