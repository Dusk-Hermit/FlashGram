"""Explicit replay-only adaptations to the pinned target chat template."""
import json
from copy import deepcopy


class ReplayTemplateError(ValueError):
    pass


class ReplayTemplateRenderer:
    def __init__(self, tokenizer, *, qwen=False):
        self.tokenizer = tokenizer
        self.qwen = qwen
        self.thinking = True
        self.notes = set()

    def begin_turn(self, message):
        # Qwen's empty-reasoning complete turn has two consecutive newlines.
        # Its thinking generation prefix has one: BPE need not be prefix stable.
        # Use the template's own non-thinking prefix when no reasoning is recorded.
        self.thinking = bool(message.get('reasoning_content', '').strip())
        if self.qwen:
            self.notes.add('qwen_thinking_prefix_matches_recorded_reasoning_presence')

    def render(self, messages, tools, *, generation):
        messages = deepcopy(messages)
        if self.qwen:
            leading = []
            while messages and messages[0]['role'] in ('system', 'developer'):
                leading.append(messages.pop(0))
            if leading:
                if len(leading) == 1 and leading[0]['role'] == 'system':
                    messages.insert(0, leading[0])
                else:
                    # Preserve order and distinguish source instruction roles;
                    # Qwen has one leading system slot, no developer role.
                    messages.insert(0, dict(role='system', content='\n\n'.join(
                        '<source_'+m['role']+'>\n'+m['content']+'\n</source_'+m['role']+'>' for m in leading)))
                    self.notes.add('leading_instruction_roles_serialized_into_qwen_system')
            for message in messages:
                for call in message.get('tool_calls', []):
                    fn = call.get('function', call)
                    if isinstance(fn.get('arguments'), str):
                        fn['arguments'] = json.loads(fn['arguments'])
                    if not isinstance(fn.get('arguments'), dict):
                        raise ReplayTemplateError('Qwen function arguments must be JSON object')
            self.notes.add('qwen_tool_arguments_parsed_to_mapping')
        kwargs = dict(tools=tools or None, tokenize=True, add_generation_prompt=generation)
        if self.qwen:
            kwargs.update(enable_thinking=self.thinking, preserve_thinking=True)
        try:
            result = self.tokenizer.apply_chat_template(messages, **kwargs)
        except Exception as exc:
            # Convert only known template/data exceptions; other programming or
            # resource failures must still fail the process, not hide as rows.
            if type(exc).__module__.startswith('jinja2') or isinstance(exc, (ValueError, TypeError, KeyError)):
                raise ReplayTemplateError(f'{type(exc).__name__}: {exc}') from exc
            raise
        if hasattr(result, 'keys') and 'input_ids' in result:
            result = result['input_ids']
        return result
