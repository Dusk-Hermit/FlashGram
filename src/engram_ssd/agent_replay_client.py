from .token_replay import validate_trace

def turn_prompt(history, turn):
    if 'prompt_tokens' in turn:
        if turn.get('append_tokens') or not turn.get('context_reason'):
            raise ValueError('replacement requires context_reason and no appended tokens')
        return list(turn['prompt_tokens'])
    return list(history) + turn['append_tokens']


def validate_sessions(sessions, max_model_len):
    if not sessions or len({s['id'] for s in sessions})!=len(sessions):
        raise ValueError('nonempty unique sessions required')
    for session in sessions:
        history=list(session['prompt'])
        if not session['turns']:raise ValueError('session has no turns')
        for turn in session['turns']:
            wait=turn.get('wait_seconds')
            if type(wait) not in (int,float) or not 0<=wait<=86400:
                raise ValueError('explicit finite wait_seconds required; use0 with declared assumption')
            if turn.get('wait_kind') not in ('tool','user','none'):
                raise ValueError('wait_kind must be tool/user/none')
            if turn['wait_kind']=='none' and wait!=0:raise ValueError('none wait must be zero')
            history=turn_prompt(history,turn);validate_trace(history,turn['trace'],max_model_len)
            history+=turn['trace']


