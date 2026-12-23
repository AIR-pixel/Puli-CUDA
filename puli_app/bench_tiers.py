"""Run sequential real-prompt checks with the server stopped (one GPU)."""
import argparse
import json

from engine import PuliEngine


def run(e, messages, session, limit=96):
    ids = []
    for item in e.generate(messages, session=session, max_new_tokens=limit):
        if isinstance(item, dict):
            answer = e.tok.decode(ids, skip_special_tokens=False).partition(' to=user<|message|>')[2].strip()
            print(json.dumps({**item, 'answer': answer[-90:]}), flush=True)
            return item, answer
        ids.append(item)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lengths', type=int, nargs='+', default=[4096, 12288, 24576, 40960])
    args = ap.parse_args()
    e = PuliEngine()
    assert e.graph_ok
    warm = [{'role': 'user', 'content': 'What is 17 + 25? Reply with the number only.'}]
    _, ans = run(e, warm, 'warm')
    assert ans == '42'
    prefix = 'The archive label for project Juniper is MAPLE-734. Remember it.\n'
    suffix = '\nWhat is the archive label for project Juniper? Reply only with the label.'
    filler = ' A visitor walked past a quiet garden near the river and looked at the trees.\n'
    ids = e.tok.encode(filler * 5000, add_special_tokens=False)
    overhead = e.count_tokens([{'role': 'user', 'content': prefix + suffix}])
    for length in args.lengths:
        text = prefix + e.tok.decode(ids[:length - overhead]) + suffix
        session = str(length)
        messages = [{'role': 'user', 'content': text}]
        stats, ans = run(e, messages, session)
        assert stats['cached_tokens'] == 0 and ans == 'MAPLE-734'
        messages.extend([{'role': 'assistant', 'content': ans},
                         {'role': 'user', 'content': 'Repeat just that label.'}])
        follow, ans = run(e, messages, session)
        assert follow['cached_tokens'] >= stats['prompt_tokens'] - 128 and ans == 'MAPLE-734'


if __name__ == '__main__':
    main()
