"""Strict token-level trace contract and diagnostic input ledger (no GPU imports)."""
import math
import re


def validate_trace(prompt, trace, max_model_len=4608):
    for label, ids in [('prompt', prompt), ('trace', trace)]:
        if not isinstance(ids, list) or not ids or any(type(i) is not int or i < 0 for i in ids):
            raise ValueError(label + ' must contain nonnegative integer token IDs')
    if len(prompt) + len(trace) > max_model_len:
        raise ValueError('trace exceeds model context; silent truncation forbidden')


class InputLedger:
    """Checks actual runner tokens/positions; final emitted token has no next forward."""
    def __init__(self, requests, max_model_len=4608):
        self.expected = {}
        self.seen = {}
        self.calls = {}
        self.internal_ids = {}
        if not 1 <= len(requests) <= 32:
            raise ValueError('diagnostic request bound exceeded')
        for row in requests:
            key = row['worker_request_id']
            if key in self.expected:
                raise ValueError('duplicate request ID')
            validate_trace(row['prompt'], row['trace'], max_model_len)
            self.expected[key] = row['prompt'] + row['trace'][:-1]
            self.seen[key] = set()
            self.calls[key] = 0

    def observe(self, key, tokens, positions):
        if key not in self.expected:
            matches = [k for k in self.expected if re.fullmatch(re.escape(k) + r'-[0-9a-f]{8}', key)]
            if len(matches) != 1:
                raise ValueError('unexpected request during audit: ' + key)
            external = matches[0]
            previous = self.internal_ids.setdefault(external, key)
            if previous != key:
                raise ValueError('request identity reused during audit')
            key = external
        if len(tokens) != len(positions) or not tokens:
            raise ValueError('invalid actual input batch')
        expected = self.expected[key]
        for token, pos in zip(tokens, positions):
            if pos < 0 or pos >= len(expected) or token != expected[pos]:
                raise ValueError(f'replay input mismatch {key} position={pos}')
            self.seen[key].add(pos)
        self.calls[key] += 1

    def report(self):
        rows = [dict(request_id=k, expected_positions=len(v),
                     observed_positions=len(self.seen[k]), calls=self.calls[k],
                     complete=self.seen[k] == set(range(len(v))))
                for k, v in self.expected.items()]
        return dict(complete=all(r['complete'] for r in rows), requests=rows)


def compare_logprobs(reference, replay, tolerance=0.1):
    if len(reference) != len(replay) or not reference:
        raise ValueError('logprob coverage differs')
    if any(v is None or not math.isfinite(v) for v in reference + replay):
        raise ValueError('missing/nonfinite forced-token logprob')
    delta = [abs(a-b) for a,b in zip(reference,replay)]
    return dict(pass_within_tolerance=max(delta) <= tolerance,
                max_abs_difference=max(delta), tolerance=tolerance, tokens=len(delta))
