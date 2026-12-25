"""Compile normalized recorded conversations into the forced-token client contract.

No model/tool execution, truncation, sampling, or inferred call/result pairing.
Native target template only: an unrepresentable assistant prefix is quarantined.
"""
import hashlib
import json
import math
from copy import deepcopy
from .agent_replay_client import validate_sessions
from .token_replay import validate_trace


class CompileError(ValueError):
    pass


class RecordedEventsRenderer:
    """Explicit portable text protocol, NEVER an automatic native fallback.

    Useful for datasets without native function schemas. Every source message
    field is serialized; tokenizer sees ordinary text. Counts differ from native
    tool syntax, so all cache paths must use this same frozen protocol.
    """
    def __init__(self, native):
        self.native = native

    def begin_turn(self, message):
        # Reasoning is serialized in event text in this explicit protocol, not
        # in the target template's reasoning slot.
        if hasattr(self.native, 'begin_turn'):
            self.native.begin_turn({'reasoning_content': ''})

    @property
    def notes(self):
        return getattr(self.native, 'notes', set())

    def render(self, messages, tools, *, generation):
        converted = []
        if tools:
            converted.append(dict(role='system', content='<recorded_tool_definitions>\n'+
                json.dumps(tools, ensure_ascii=False, sort_keys=True)+'\n</recorded_tool_definitions>'))
        for message in messages:
            role = message['role']
            if role == 'tool':
                role = 'user'
            converted.append(dict(role=role, content='<recorded_event>\n'+
                json.dumps(message, ensure_ascii=False, sort_keys=True)+'\n</recorded_event>'))
        return self.native.render(converted, [], generation=generation)


def sha(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(',', ':')).encode()).hexdigest()


def compile_session(record, renderer, *, max_model_len, tool_wait_seconds,
                    user_wait_seconds=0, allow_context_replacement=False,
                    allow_context_prefix=False):
    """renderer.render(messages, tools, generation=bool) returns target token IDs.

    The forced output is a *suffix of the complete rendered assistant turn*,
    including its template terminator. Encoding plain text separately is wrong
    for special markers, tool syntax and BPE boundaries.
    """
    for wait in (tool_wait_seconds, user_wait_seconds):
        if type(wait) not in (float, int) or not math.isfinite(wait) or not 0 <= wait <= 86400:
            raise CompileError('explicit finite simulated wait required')
    messages = record['messages']
    tools = record.get('tools', [])
    if not isinstance(messages, list) or not messages:
        raise CompileError('empty messages')
    notes = record.get('conversion_notes', [])
    # Toucan already includes the source declarations in its system prompt.
    render_tools = [] if 'embedded_source_tool_declarations_retained_no_second_injection' in notes else tools
    turns = []; previous = None; last_index = -1; identities = []
    for i, message in enumerate(messages):
        if message.get('role') != 'assistant':
            continue
        if message.get('bootstrap_history'):
            continue
        if hasattr(renderer, 'begin_turn'):
            renderer.begin_turn(message)
        if i == 0 or (i > 0 and messages[i-1].get('role') == 'assistant'):
            raise CompileError('assistant turn boundary unresolved')
        prompt = renderer.render(deepcopy(messages[:i]), deepcopy(render_tools), generation=True)
        complete = renderer.render(deepcopy(messages[:i+1]), deepcopy(render_tools), generation=False)
        if not isinstance(prompt, list) or not isinstance(complete, list):
            raise CompileError('renderer must return token ID lists')
        if complete[:len(prompt)] != prompt:
            raise CompileError(f'assistant_generation_prefix_mismatch: message {i}; no body-encoding fallback')
        trace = complete[len(prompt):]
        if len(complete) > max_model_len:
            if allow_context_prefix and turns:
                break
            raise CompileError(f'context_limit: message={i} prompt_tokens={len(prompt)} output_tokens={len(trace)} required_at_least={len(complete)} limit={max_model_len}')
        validate_trace(prompt, trace, max_model_len)
        # A template can accept kwargs while silently ignoring their contents.
        # Do not count dropped reasoning, calls or tool schemas as replayed data.
        for field in ('content', 'reasoning_content', 'tool_calls'):
            value = message.get(field)
            if value and (not isinstance(value, str) or value.strip()):
                probe = deepcopy(messages[:i+1])
                probe[-1][field] = [] if field == 'tool_calls' else ''
                if renderer.render(probe, deepcopy(render_tools), generation=False) == complete:
                    raise CompileError(f'template_ignores_assistant_{field}: message {i}')
        if render_tools and renderer.render(deepcopy(messages[:i]), [], generation=True) == prompt:
            raise CompileError('template_ignores_tool_definitions')
        between = messages[last_index+1:i]
        kind = ('none' if previous is None else
                'tool' if any(m['role'] == 'tool' or m.get('observation_kind') == 'tool' for m in between) else 'user')
        wait = tool_wait_seconds if kind == 'tool' else user_wait_seconds if kind == 'user' else 0
        turn = dict(trace=trace, append_tokens=[], wait_seconds=wait, wait_kind=kind,
                    source_message_index=i)
        if previous is None:
            initial = prompt
        elif prompt[:len(previous)] == previous:
            turn['append_tokens'] = prompt[len(previous):]
        elif allow_context_replacement:
            turn.update(prompt_tokens=prompt, context_reason='target_template_rerendered_recorded_history')
        else:
            raise CompileError(f'nonappend_history: message {i}; explicit context replacement opt-in required')
        identities.append(dict(prompt_tokens=len(prompt), output_tokens=len(trace),
                               prompt_sha256=sha(prompt), trace_sha256=sha(trace)))
        turns.append(turn); previous = complete; last_index = i
    if not turns:
        raise CompileError('no model turns')
    session = dict(id=record['session_id'], prompt=initial, turns=turns,
                   source=record['source'], group_id=record['group_id'],
                   locator=record['locator'])
    if allow_context_prefix:
        session['context_prefix_allowed']=True
        session['omitted_assistant_turns']=sum(m['role']=='assistant' and not m.get('bootstrap_history') for m in messages[last_index+1:])
    validate_sessions([session], max_model_len)
    audit = dict(session_id=session['id'], source=session['source'], group_id=session['group_id'],
                 normalized_sha256=sha(record), turns=identities,
                 template_adaptations=sorted(getattr(renderer, 'notes', [])),
                 bootstrap_history_messages=sum(bool(m.get('bootstrap_history')) for m in messages),
                 context_replacements=sum('prompt_tokens' in t for t in turns),
                 tools_injected=bool(render_tools), conversion_notes=notes,
                 unconsumed_trailing_messages=len(messages)-last_index-1,
                 qualification='token_contract_validated_gpu_replay_pending')
    return session, audit
