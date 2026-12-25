import json
NAMES={'generic':'Qwen3-30B-A3B'}

def init_renderer(f,model):
    global renderer
    if f not in ("generic","qwen","deepseek"):raise ValueError("unsupported family")
    if f in ('qwen','deepseek'):
        from engram_ssd.agent_trace import official_renderer
        renderer,_=official_renderer(model,replay=True)
    else:
        from transformers import AutoTokenizer
        from engram_ssd.agent_replay_template import ReplayTemplateRenderer
        tok=AutoTokenizer.from_pretrained(model,local_files_only=True,trust_remote_code=False)
        from qwen_render import replay_renderer
        renderer=replay_renderer(tok,NAMES[f])


def compile_item(raw,source,context):
    from engram_ssd.agent_trace_compile import CompileError,compile_session
    from engram_ssd.agent_replay_template import ReplayTemplateError
    row=json.loads(raw)
    try:
        sess,_=compile_session(row,renderer,max_model_len=context,tool_wait_seconds=.05,
                               allow_context_prefix=True,allow_context_replacement=True)
        return 'ok',sess
    except (CompileError,ReplayTemplateError) as e:
        return 'reject',str(e).split(':')[0][:100]
