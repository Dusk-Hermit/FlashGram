"""Loopback vLLM server. Forward recorded output IDs to upstream's native trace sampler."""
from vllm.entrypoints.openai.completion.protocol import CompletionRequest


def enable_replay():
    original = CompletionRequest.to_sampling_params
    def to_sampling_params(self, *args, **kwargs):
        p = original(self, *args, **kwargs)
        trace = (self.vllm_xargs or {}).get("recorded_trace")
        if trace is not None:
            if not trace or len(trace) != self.max_tokens or any(type(i) is not int or i < 0 for i in trace):
                raise ValueError("recorded_trace must contain max_tokens valid IDs")
            p.trace_decode_token_ids = trace
            p.extra_args = {k:v for k,v in (p.extra_args or {}).items() if k != "recorded_trace"} or None
        return p
    CompletionRequest.to_sampling_params = to_sampling_params


if __name__ == "__main__":
    enable_replay()
    # vLLM broadcasts utility calls but normally returns only the first DP
    # replica's results. Expose exactly the two benchmark checks to this loopback client.
    from fastapi import Request
    from vllm.entrypoints.serve.dev.rpc.api_router import router, engine_client
    @router.post("/engram_window_control")
    async def window_control(request: Request):
        body=await request.json()
        method=body["method"]
        if method not in ("engram_resident_proof","engram_reset_window"):
            raise ValueError("unknown window control")
        engine=engine_client(request).engine_core
        rows=await engine.call_utility_all_async("collective_rpc",method,60,(),{})
        return {"replicas":rows}
    from vllm.entrypoints.launchers.api_server.entry import main
    main()
