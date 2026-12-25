import hashlib,json
from pathlib import Path

def canonical_bytes(value):
    return json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode()


def official_renderer(model, *, replay=False):
    from vllm.tokenizers import get_tokenizer

    from .model_spec import describe

    model = Path(model).resolve(strict=True)
    config = json.loads((model / "config.json").read_text())
    spec = describe(config)
    mode = "deepseek_v41" if spec.family == "deepseek_v4_1" else "auto"
    tokenizer = get_tokenizer(str(model), tokenizer_mode=mode, trust_remote_code=False)

    class Renderer:
        def render(self, messages, tools, *, generation):
            result = tokenizer.apply_chat_template(
                messages, tools=tools or None, tokenize=True,
                add_generation_prompt=generation
            )
            # Transformers 5 may return BatchEncoding by default. The replay
            # contract is a single flat sequence, never a padded tensor batch.
            if hasattr(result, 'keys') and 'input_ids' in result:
                result = result['input_ids']
            return result

        def __call__(self, messages, tools):
            return self.render(messages, tools, generation=True)

        def encode_body(self, message):
            body = message.get("reasoning_content", "") + message["content"]
            body += (
                json.dumps(message.get("tool_calls", []), ensure_ascii=False)
                if message.get("tool_calls")
                else ""
            )
            return tokenizer.encode(body, add_special_tokens=False)

    import inspect

    renderer_path = Path(inspect.getsourcefile(tokenizer.apply_chat_template))
    files = sorted(
        p
        for p in model.iterdir()
        if p.is_file()
        and (
            "tokenizer" in p.name
            or p.name in ("special_tokens_map.json", "chat_template.jinja")
        )
    )
    digest = hashlib.sha256()
    for path in files:
        with path.open("rb") as stream:
            digest.update(path.name.encode())
            digest.update(hashlib.file_digest(stream, "sha256").digest())
    provenance = {
        "model_id": str(model),
        "model_config_sha256": hashlib.sha256(
            (model / "config.json").read_bytes()
        ).hexdigest(),
        "tokenizer_sha256": digest.hexdigest(),
        "renderer_sha256": hashlib.sha256(renderer_path.read_bytes()).hexdigest(),
        "hash_sha256": hashlib.sha256(canonical_bytes(spec.__dict__)).hexdigest(),
        "table_rows": list(spec.head_sizes),
        "renderer": f"pinned_vllm:{mode}",
        "hash_identity_scope": "model_descriptor; cross_implementation_golden_is_separate",
    }
    if replay:
        from .agent_replay_template import ReplayTemplateRenderer
        provenance['replay_template_adapter'] = 'native-replay-v2'
        provenance['replay_template_adapter_sha256'] = hashlib.sha256(
            Path(__file__).with_name('agent_replay_template.py').read_bytes()).hexdigest()
        return ReplayTemplateRenderer(tokenizer, qwen=spec.family == 'qwen3_8_flash_next'), provenance
    return Renderer(), provenance
