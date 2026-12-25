"""Pure helpers for the five-method paired matrix and bounded profile exports."""
import json
import re
from pathlib import Path

CASE = re.compile(r'(in\d+-out\d+-c\d+)')
EXPECTED_CASES = {f'in{length}-out32-c{concurrency}' for length in (128,1024,1984) for concurrency in (1,4)}


def batch_context(batch):
    ids = list(batch.req_ids[:batch.num_reqs])
    cases = {m.group(1) for value in ids if (m := CASE.search(value))}
    if not ids or len(cases) != 1 or any(CASE.search(value) is None for value in ids):
        return None
    if any('-warm-' in value for value in ids):
        return None
    phases = [bool(v) for v in batch.is_prefilling_np[:batch.num_reqs]]
    return {'case_id': next(iter(cases)), 'request_ids': ids,
            'phase': 'mixed' if any(phases) and not all(phases) else 'prefill' if any(phases) else 'decode',
            'scheduled_tokens': int(batch.num_tokens), 'active_requests': int(batch.num_reqs)}


def label_records(records):
    """Join only explicit benchmark request IDs; startup/warmups are excluded."""
    for record in records:
        chunks = record.get('request_chunks', [])
        ids = [c.get('request_id', '') for c in chunks]
        cases = {m.group(1) for value in ids if (m := CASE.search(value))}
        if (not ids or len(cases) != 1 or any(CASE.search(value) is None for value in ids)
                or any('-warm-' in value for value in ids)):
            record['warmup'] = True
        else:
            record['case_id'] = next(iter(cases))
            record['scheduled_tokens'] = sum(c.get('token_count', 0) for c in chunks)
            record['active_requests'] = len(chunks)
    return records


def validate_resources(ack, *, close, ssd):
    ranks = ack.get('results', [])
    if len(ranks) != 8 or {r.get('rank') for r in ranks} != set(range(8)):
        raise ValueError('matrix profile requires eight resource receipts')
    for rank in ranks:
        if (rank.get('profiling_disabled') is not False
                or rank.get('lookup_audit_installed') is not False
                or rank.get('resources_closed') is not close):
            raise ValueError('profile resource lifecycle receipt incomplete')
        if ssd and {m.get('layer') for m in rank.get('modules', [])} != {1, 14}:
            raise ValueError('both SSD modules required')
    return ranks


def collect(root, *, ssd):
    root = Path(root)
    reports = []
    if ssd:
        analyses = sorted(root.glob('timeline/*/analysis.json'))
        if len(analyses) != 16:
            raise ValueError(f'expected 16 per-rank/module timelines, found {len(analyses)}')
        for path in analyses:
            data = json.loads(path.read_text())
            snapshot = json.loads((path.parent/'snapshot.json').read_text())
            if data.get('status') != 'pass' or snapshot.get('dropped'):
                raise ValueError('device profile empty or truncated: '+str(path))
            if {g['key'][0] for g in data.get('groups', [])} != EXPECTED_CASES:
                raise ValueError('profile case coverage incomplete: '+str(path))
            # Require the actual model-stage markers; never fabricate a window.
            for group in data.get('groups', []):
                if 'first_block_us' not in group.get('metrics', {}):
                    raise ValueError('Transformer timing markers missing in '+str(path))
            reports.append({'source':str(path), 'analysis':data})
    baseline = sorted(root.glob('rank-*-compute.json'))
    if len(baseline) != 8:
        raise ValueError('eight per-rank compute event exports required')
    compute = [json.loads(p.read_text()) for p in baseline]
    if any({g.get('case_id') for g in r.get('groups', [])} != EXPECTED_CASES or r.get('dropped') for r in compute):
        raise ValueError('compute profile empty or truncated')
    return {'status':'pass','device_timelines':reports,'compute':compute,
            'clock_scope':'same GPU only; no CPU/GPU or cross-rank absolute timestamp subtraction',
            'baseline_limit':'HBM/DRAM export compute/Engram forward spans; SSD fetch/planner/IO stages are not applicable',
            'io_limit':'io_and_extract_us includes submit/wait/extract/dequant; not pure device DMA latency'}
