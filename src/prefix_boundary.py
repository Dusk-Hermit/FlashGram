"""Check vLLM prefix reuse and start every timing window with cold reusable KV blocks."""
import time

from engram_ssd.service import request


def clear_prefix_cache(port):
    for attempt in range(1, 21):
        reply = request('127.0.0.1', port, '/reset_prefix_cache', {}, timeout=30)
        if reply.get('success') is True:
            return {'scope': 'local_device', 'success': True, 'attempts': attempt}
        time.sleep(0.25)
    raise RuntimeError('vLLM did not confirm a successful prefix reset')


def check_reuse(port, model):
    # Each prompt has unique token pairs to avoid spurious internal repeats.
    prompt = list(range(1000, 9192))
    reply = [101, 102]
    def cached(prompt_ids):
        body = dict(model=model, prompt=prompt_ids, temperature=0, max_tokens=2,
                    ignore_eos=True, return_token_ids=True, vllm_xargs={'recorded_trace': reply})
        result = request('127.0.0.1', port, '/v1/completions', body, timeout=180)
        if result['choices'][0].get('token_ids') != reply:
            raise ValueError('prefix check: forced output mismatch')
        value = (result['usage'].get('prompt_tokens_details') or {}).get('cached_tokens')
        if type(value) is not int:
            raise ValueError('prefix check: missing per-request cached token count')
        return value
    clear_prefix_cache(port)
    cold = cached(prompt)
    follow = prompt + reply + [104, 105]
    warm = cached(follow)
    clear_prefix_cache(port)
    after_reset = cached(follow)
    if cold != 0 or warm <= 0 or after_reset != 0:
        raise ValueError(f'prefix check failed: cold={cold}, warm={warm}, after_reset={after_reset}')
    return dict(cold=cold, follow_up=warm, after_reset=after_reset)
