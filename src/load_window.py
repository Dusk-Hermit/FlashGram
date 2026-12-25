"""Measure causal sessions on a streaming completion endpoint for a fixed wall window."""
import asyncio
import hashlib
import json
import math
import random
from functools import lru_cache
import time
from collections import Counter
from pathlib import Path

from engram_ssd.agent_replay_client import turn_prompt


SERVING_CONTEXT_TOKENS = 32768


@lru_cache(maxsize=32)
def frozen(path, digest):
    raw=Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=digest:
        raise ValueError(f"changed trace {path}")
    return raw


def unpack(entry, context_limit=SERVING_CONTEXT_TOKENS):
    item=entry
    if "turns" not in entry:
        item=json.loads(frozen(entry["file"],entry["sha256"]))
        if (item["id"],item["group_id"]) != (entry["id"],entry["group_id"]):
            raise ValueError("cohort identity mismatch")
    # Include the recorded reply and any history replacement before admitting
    # a turn. Apply the same boundary to archived sessions and fresh cohorts.
    length=len(item["prompt"])
    for i,turn in enumerate(item["turns"]):
        if "prompt_tokens" in turn:
            length=len(turn["prompt_tokens"])
        else:
            length+=len(turn["append_tokens"])
        length+=len(turn["trace"])
        if length>context_limit:
            return dict(item,turns=item["turns"][:i],
                        omitted_assistant_turns=item.get("omitted_assistant_turns",0)+len(item["turns"])-i)
    return item


def cohort(prepared, family, sources, split, seed):
    groups=[]
    for source in sources:
        entries=json.loads((prepared/family/source/"cohorts.json").read_text())[split]
        group=[(source,entry) for entry in entries]
        random.Random(f"{seed}:{source}").shuffle(group)
        groups.append(group)
    return [g[i] for i in range(max(map(len,groups),default=0)) for g in groups if i<len(g)]


def distribution(sessions):
    by_source={}
    for source,entry in sessions:
        s=unpack(entry)
        n=len(s["prompt"])
        row=by_source.setdefault(source,Counter())
        row["context_omitted_turns"]+=s.get("omitted_assistant_turns",0)
        if not s["turns"]:
            row["first_turn_exceeds_context"]+=1
            continue
        row["sessions"]+=1
        for t in s["turns"]:
            n=len(t["prompt_tokens"]) if "prompt_tokens" in t else n+len(t["append_tokens"])
            row["requests"]+=1
            row["prompt_tokens"]+=n
            row["requests_lt_4096"]+=n<4096
            row["tokens_in_prompts_lt_4096"]+=n if n<4096 else 0
            n+=len(t["trace"])
    return by_source


def quantile(xs, q):
    return sorted(xs)[max(0, math.ceil(q * len(xs)) - 1)] if xs else None


def ttft_quantile(rows, q):
    # Kaplan-Meier estimate includes requests still awaiting their first token at cutoff.
    groups = {}
    for r in rows:
        d = r.get("ttft", r["observed"])
        events = groups.setdefault(d, [0, 0])
        events[int("ttft" not in r)] += 1
    risk, survival = len(rows), 1.
    for d, (observed, censored) in sorted(groups.items()):
        survival *= 1 - observed / risk
        if survival <= 1 - q + 1e-12:
            return d
        risk -= observed + censored
    return None


def metrics(body):
    from prometheus_client.parser import text_string_to_metric_families
    totals = Counter()
    wanted = {"vllm:num_requests_waiting", "vllm:num_requests_running",
              "vllm:request_queue_time_seconds_sum", "vllm:request_queue_time_seconds_count",
              "vllm:prompt_tokens_cached_total","vllm:prompt_tokens_by_source_total","vllm:prompt_tokens_total","vllm:kv_cache_usage_perc","vllm:num_preemptions_total","vllm:generation_tokens_total"}
    for family in text_string_to_metric_families(body):
        for s in family.samples:
            if s.name in wanted and (not s.name.endswith("by_source_total") or
                                      s.labels.get("source") == "local_compute"):
                totals[s.name] += s.value
    return dict(totals)


async def window(url, model, sessions, concurrency, seconds, dp, *, clock=time.monotonic, context_limit=SERVING_CONTEXT_TOKENS):
    import aiohttp
    if concurrency < 1 or seconds <= 0 or not sessions:
        raise ValueError("positive load and a nonempty independent session cohort required")
    rows, queue, lag = [], [], []
    iterator = iter(sessions)
    exhausted_slots = 0
    completed_sessions = 0
    half_output=[0,0]
    half_input=[0,0]
    timeout = aiohttp.ClientTimeout(total=seconds + 20)
    async with aiohttp.ClientSession(timeout=timeout, connector=aiohttp.TCPConnector(limit=0)) as http:
        async def scrape():
            async with http.get(url + "/metrics") as resp:
                resp.raise_for_status()
                return metrics(await resp.text())
        before = await scrape()
        start = clock()
        end = start + seconds

        async def sampler():
            expected=clock()
            while clock() < end:
                lag.append(max(0,clock()-expected))
                now = await scrape()
                if clock() >= end:
                    return
                queue.append((clock() - start, now.get("vllm:num_requests_waiting"),
                              now.get("vllm:num_requests_running"),now.get("vllm:kv_cache_usage_perc"),now.get("vllm:num_preemptions_total")))
                expected=clock()+1
                await asyncio.sleep(1)

        async def lane(slot):
            nonlocal exhausted_slots, completed_sessions
            for source, entry in iterator:
                s=unpack(entry,context_limit)
                if not s["turns"]:
                    continue
                h = s["prompt"]
                for i, turn in enumerate(s["turns"]):
                    await asyncio.sleep(turn["wait_seconds"])
                    old=h
                    h = turn_prompt(h, turn)
                    common=len(old) if i and 'prompt_tokens' not in turn else 0
                    if i and 'prompt_tokens' in turn:
                        for x,y in zip(old,h):
                            if x!=y:break
                            common+=1
                    trace = turn["trace"]
                    payload = dict(model=model, prompt=h, temperature=0, max_tokens=len(trace), ignore_eos=True,
                                   return_token_ids=True, stream=True, stream_options={"include_usage": True},
                                   vllm_xargs={"recorded_trace":trace})
                    data = json.dumps(payload,separators=(",",":")).encode()
                    sent = clock()
                    if sent >= end:
                        return
                    r = dict(source=source, session=s["id"], turn=i,new_input=len(h)-common,lane=slot, dp=slot % dp, prompt=len(h),
                             output=0, done=False, sent=sent-start, observed=end-sent)
                    rows.append(r)
                    headers = {"Content-Type":"application/json","X-data-parallel-rank":str(slot % dp)}
                    async with http.post(url + "/v1/completions", data=data, headers=headers) as resp:
                        if resp.status != 200:
                            raise RuntimeError(f"HTTP {resp.status}: {(await resp.text())[:1500]}")
                        done = False
                        async for line in resp.content:
                            now = clock()
                            if now >= end:
                                return
                            if not line.startswith(b"data:"):
                                continue
                            raw = line[5:].strip()
                            if raw == b"[DONE]":
                                done = True
                                break
                            msg = json.loads(raw)
                            if "error" in msg:
                                raise RuntimeError(str(msg["error"]))
                            if msg.get("metrics"):
                                r["server_metrics"] = msg["metrics"]
                            for choice in msg.get("choices", []):
                                ids = choice.get("token_ids") or []
                                if ids:
                                    offset = r["output"]
                                    if ids != trace[offset:offset+len(ids)]:
                                        raise ValueError("streamed output differs from recorded trace")
                                    half=int(now-start >= seconds/2)
                                    half_output[half]+=len(ids)
                                    if "ttft" not in r:
                                        half_input[half]+=len(h)
                                    r.setdefault("ttft", now - sent)
                                    r["last_s"]=now-sent
                                    r["output"] += len(ids)
                        if not done or r["output"] != len(trace):
                            raise ValueError("incomplete stream before window deadline")
                        r["done"] = True
                    h = h + trace
                completed_sessions += 1
            exhausted_slots += 1

        clients = asyncio.gather(*(lane(i) for i in range(concurrency)))
        monitor = asyncio.create_task(sampler())
        try:
            finished, _ = await asyncio.wait([clients, monitor], timeout=seconds,
                                              return_when=asyncio.FIRST_COMPLETED)
            for task in finished:
                await task
        finally:
            for task in (clients, monitor):
                task.cancel()
            await asyncio.gather(clients, monitor, return_exceptions=True)
        elapsed = clock() - start
        after = await scrape()
    def delta(name):
        if name in before and name in after and after[name] >= before[name]:
            return after[name] - before[name]
    waits = [s[1] for s in queue if s[1] is not None]
    observed = [r for r in rows if "ttft" in r]
    pre = delta("vllm:prompt_tokens_by_source_total")
    pre_metric="vllm:prompt_tokens_by_source_total/local_compute"
    cached=delta("vllm:prompt_tokens_cached_total")
    if pre is None or cached is None:
        raise ValueError("missing local compute or cached prompt-token counter")
    qs = delta("vllm:request_queue_time_seconds_sum")
    qc = delta("vllm:request_queue_time_seconds_count")
    bins={}
    for name,lo,hi in (("lt1k",0,1024),("1k-4k",1024,4096),("4k-16k",4096,16384),("ge16k",16384,10**10)):
        subset=[r for r in rows if lo<=r["prompt"]<hi]
        bins[name]=dict(n=len(subset),first=sum("ttft" in r for r in subset),p50=ttft_quantile(subset,.5),
                        p95=ttft_quantile(subset,.95))
    server={}
    for field in ("queue_time_ms","time_to_first_token_ms","generation_time_ms"):
        values=[r["server_metrics"][field] for r in rows if r.get("server_metrics",{}).get(field) is not None]
        server[field]=dict(n=len(values),p50=quantile(values,.5),p95=quantile(values,.95))
    return dict(counters_start=before,counters_end=after,input_counter=pre_metric,local_prefill_tokens=pre,cached_prompt_tokens=cached,concurrency=concurrency, seconds=seconds, elapsed=elapsed,
                status="source_exhausted" if exhausted_slots or elapsed < seconds*.995 else "pass",
                requests=len(rows), first_tokens=len(observed), no_first=len(rows)-len(observed),
                completed_sessions=completed_sessions, exhausted_lanes=exhausted_slots,
                ttft_p50=ttft_quantile(rows,.5), ttft_p95=ttft_quantile(rows,.95),
                first_token_input_tps=sum(r["prompt"] for r in observed)/seconds,
                output_tps=sum(r["output"] for r in rows)/seconds,
                engine_input_tps=pre/seconds if pre is not None else None,
                queue_mean_s=qs/qc if qc and qs is not None else None,
                queue_busy_fraction=sum(x>0 for x in waits)/len(waits) if waits else None,
                half_window_output_tps=[n*2/seconds for n in half_output],
                half_window_first_token_input_tps=[n*2/seconds for n in half_input],
                offered_input_tps=sum(r["prompt"] for r in rows)/seconds,
                client_lag_p95_s=quantile(lag,.95),client_lag_max_s=max(lag,default=None),
                queue_samples=queue, rows=rows,request_length_bins=bins,server_request_metrics=server,
                sent_by_source=Counter(r["source"] for r in rows),sent_by_dp=Counter(r["dp"] for r in rows),
                mean_running=sum(x[2] for x in queue if x[2] is not None)/max(1,sum(x[2] is not None for x in queue)))
