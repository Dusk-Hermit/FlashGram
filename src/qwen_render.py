from engram_ssd.agent_replay_template import ReplayTemplateRenderer

def replay_renderer(tokenizer, model):
    """Both native templates require a mapping of tool-call args and a thinking-aware prefix."""
    if model=="GLM-4.7-Flash":
        target=tokenizer
        class GlmTemplate:
            def apply_chat_template(self,messages,**kwargs):
                kwargs.pop("preserve_thinking",None)
                return target.apply_chat_template(messages,clear_thinking=False,**kwargs)
        tokenizer=GlmTemplate()
        return ReplayTemplateRenderer(tokenizer,qwen=True)
    class QwenTraceRenderer(ReplayTemplateRenderer):
        def render(self,messages,tools,*,generation):
            ids=super().render(messages,tools,generation=generation)
            if generation:
                # Stop at the native assistant header. A fresh Qwen3 reply can
                # include a synthetic empty reasoning section absent in the
                # recorded completion. Keep any real reasoning tokens in trace.
                start=tokenizer.convert_tokens_to_ids("<|im_start|>")
                think={tokenizer.convert_tokens_to_ids(tag) for tag in ("<think>","</think>")}
                for i in range(len(ids)-1,max(-1,len(ids)-16),-1):
                    if ids[i]==start:
                        for j in range(i+1,len(ids)):
                            if ids[j] in think:
                                self.notes.add("qwen3_recorded_reply_after_native_assistant_header")
                                return ids[:j]
                        break
            return ids
    return QwenTraceRenderer(tokenizer,qwen=True)


