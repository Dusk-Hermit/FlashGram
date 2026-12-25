"""CPU-only, conservative source normalization. Not tokenizer/replay acceptance."""
import argparse, collections, hashlib, json, re, time
from pathlib import Path

class Reject(ValueError): pass

def decode(x):
    return json.loads(x) if isinstance(x,str) else x

def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()

def text(x):
    if x is None:return ''
    if not isinstance(x,str):raise Reject('nontext_content')
    return x

def definitions(raw):
    values=decode(raw) or []
    if not isinstance(values,list):raise Reject('tool_schema_not_list')
    out=[]
    for value in values:
        v=decode(value)
        if v.get('type')=='function' and isinstance(v.get('function'),dict):out.append(v)
        elif v.get('name') and isinstance(v.get('input_schema'),dict):
            out.append({'type':'function','function':{'name':v['name'],'description':v.get('description',''),'parameters':v['input_schema']}})
        else:raise Reject('unknown_tool_schema')
    return out

def atif_messages(row):
    """Preserve recorded ATIF calls/results; never infer missing arguments.

    ATIF is an interchange log, not necessarily a complete wire request. The
    caller must separately qualify system prompts, tools and context compaction.
    """
    trajectory=row.get('trajectory',row)
    if trajectory.get('schema_version') not in ('ATIF-v1.2','ATIF-v1.3','ATIF-v1.4','ATIF-v1.5','ATIF-v1.6','ATIF-v1.7','ATIF-v1.8'):
        raise Reject('unsupported_atif_version')
    if trajectory.get('subagent_trajectories') or trajectory.get('continued_trajectory_ref'):
        raise Reject('atif_nested_or_continued_session_requires_expansion')
    messages=[]
    batch_protocol=row.get('atif_protocol','function_calls')=='recorded_batch'
    for i,s in enumerate(trajectory.get('steps',[]),1):
        if s.get('step_id')!=i:raise Reject('atif_nonsequential_steps')
        if s.get('source') not in ('system','user','agent'):raise Reject('unknown_atif_source')
        m={'role':'assistant' if s['source']=='agent' else s['source'],'content':text(s.get('message'))}
        if s.get('reasoning_content') is not None:m['reasoning_content']=text(s['reasoning_content'])
        calls=[]
        for c in s.get('tool_calls') or []:
            if not c.get('tool_call_id') or 'arguments' not in c:raise Reject('atif_missing_call_identity_or_arguments')
            calls.append({'id':c['tool_call_id'],'function':{'name':c.get('function_name'),'arguments':c['arguments']}})
        if calls:
            if batch_protocol:
                m['content']+='\n<recorded_tool_calls>\n'+json.dumps(calls,ensure_ascii=False,sort_keys=True)+'\n</recorded_tool_calls>'
            else:m['tool_calls']=calls
        messages.append(m)
        results=(s.get('observation') or {}).get('results',[])
        for result in results:
            if result.get('subagent_trajectory_ref'):raise Reject('atif_subagent_result_requires_expansion')
            text(result.get('content'))
            if not batch_protocol:messages.append({'role':'tool','tool_call_id':result.get('source_call_id'),'content':text(result.get('content'))})
        if batch_protocol and results:
            # One recorded observation batch may cover many terminal commands.
            # Preserve its association with the step, not invented per-call IDs.
            messages.append({'role':'user','observation_kind':'tool',
                'content':'<recorded_tool_observations>\n'+json.dumps(results,ensure_ascii=False,sort_keys=True)+'\n</recorded_tool_observations>'})
    return messages

def normalize(source,row,locator, *, anonymous_results="reject"):
    notes=[]; tools=[]
    if source=='terminalbench-atif':
        if not row.get('task_name'):raise Reject('missing_task_identity')
        raw=atif_messages(row);group='terminal-task:'+row['task_name']
        notes.append('atif_interchange_not_original_wire_prompt_audit_required')
        if row.get('atif_protocol')=='recorded_batch':
            notes.append('atif_recorded_batch_text_protocol_no_inferred_result_pairing')
    elif source=='terminalbench':
        raw=decode(row.get('steps'))
        if not raw:raise Reject('empty_steps')
        if any(re.fullmatch(r'\$\d+',str(v.get(k,''))) for v in raw for k in ('msg','obs')):raise Reject('unresolved_source_reference')
        if not row.get('task_name'):raise Reject('missing_task_identity')
        group='terminal-task:'+row['task_name']
        messages=[]
        for step in raw:
            role={'agent':'assistant','user':'user','system':'system'}.get(step.get('src'))
            if not role:raise Reject('unknown_terminal_source')
            body=text(step.get('msg')); commands=step.get('tools') or [];obs=step.get('obs')
            # Supported text-action protocol already emits command in assistant
            # text; do not duplicate it as an invented function call.
            for command in commands:
                if command.get('fn')!='bash_command' or not command.get('cmd') or command['cmd'] not in body:
                    raise Reject('terminal_action_not_preserved_in_text')
            if obs is not None and (role!='assistant' or len(commands)!=1):raise Reject('ambiguous_terminal_observation')
            messages.append({'role':role,'content':body})
            if obs is not None:messages.append({'role':'user','content':text(obs)})
        raw=messages
        notes.append('terminal_text_action_observation_as_user_requires_renderer_audit')
    elif source=='openresearcher':
        if not isinstance(row.get('question'),str) or not row['question']:raise Reject('missing_task_identity')
        raw=row.get('messages'); group='research-question:'+digest(row.get('question'))
        if not isinstance(raw,list):raise Reject('messages_not_list')
        messages=[]
        for m in raw:
            # Some exported Harmony calls have the speaker/channel separator
            # embedded in `name`, with the function moved into `channel`.
            # Recognize only this explicit signature, not arbitrary tool text.
            if (m.get('role')=='tool' and m.get('name')=='assistant<|channel|>analysis'
                    and m.get('recipient')=='code' and
                    str(m.get('channel','')).startswith('browser.')):
                m=dict(m,role='assistant',recipient=m['channel'],channel='analysis',name=None)
                notes.append('recovered_explicit_harmony_assistant_channel_signature')
            content=m.get('content')
            if not isinstance(content,list):raise Reject('research_content_not_blocks')
            parts=[]
            for b in content:
                if b.get('type')=='text':parts.append(text(b.get('text')))
                elif b.get('type')=='system_content':
                    # Explicit serialization preserves structured system metadata;
                    # it is not claimed to reproduce original provider template.
                    parts.append(json.dumps({k:v for k,v in b.items() if v is not None},ensure_ascii=False,sort_keys=True))
                    notes.append('structured_system_json_requires_renderer_audit')
                else:raise Reject('unsupported_research_block')
            v={'role':m.get('role'),'content':'\n'.join(parts)}
            if m.get('role')=='assistant' and m.get('recipient') not in (None,'all'):
                v['content']='';v['function_call']={'name':m['recipient'],'arguments':'\n'.join(parts)}
            elif m.get('role')=='assistant' and m.get('channel')=='analysis':
                v['reasoning_content']=v['content'];v['content']=''
            if m.get('role')=='tool':v['name']=m.get('name')
            messages.append(v)
        notes.append('chunk_idx_not_used_for_session_join')
        raw=messages
    else:
        raw=decode(row.get('messages'))
        if source=='open-swe':
            if not row.get('repo') or not row.get('instance_id'):raise Reject('missing_task_identity')
            group='repository:'+row['repo']; tools=definitions(row.get('tools'))
        elif source=='toucan':
            if not isinstance(row.get('question'),str) or not row['question']:raise Reject('missing_task_identity')
            group='tool-question:'+digest(row.get('question'))
            tools=definitions(row.get('available_tools'))
            notes.append('embedded_source_tool_declarations_retained_no_second_injection')
        elif source=='tau2':
            meta=row.get('meta') or {}
            domain=row.get('task_name')
            task=meta.get('task_id')
            if task is None:task=meta.get('id')
            if not domain or task is None or str(task)=='':raise Reject('missing_task_identity')
            task=str(task)
            if task.startswith(domain+'_'):task=task[len(domain)+1:]
            group='tau2:'+domain+':'+task
            notes.append('inline_tool_schema_requires_renderer_audit')
        else:raise Reject('unknown_source')
    if not isinstance(raw,list) or not raw:raise Reject('empty_messages')
    out=[];pending=[];seen=set();excluded=0;bindings=[];anonymous_batch=[]
    for index,original in enumerate(raw):
        m=decode(original);role=m.get('role');role='tool' if role=='function' else role
        if role not in ('system','developer','user','assistant','tool'):raise Reject('unknown_role')
        calls=m.get('tool_calls') or []
        if m.get('function_call'):calls=[{'function':m['function_call']}]
        if role=='tool':
            if not pending:raise Reject('orphan_result')
            cid=m.get('tool_call_id');name=m.get('name')
            if source=='tau2' and not cid and not name and all(c['owner']=='user' for c in pending):
                # All outstanding results belong to the user's private batch.
                # Count its completion without claiming a call/result pairing.
                pending.pop();excluded+=1
                notes.append('private_user_result_batch_counted_without_call_pairing')
                continue
            matches=[c for c in pending if (cid and c['id']==cid) or (not cid and name and c['name']==name)]
            if not cid and not name and len(pending)==1:matches=pending[:]
            if len(matches)!=1 or anonymous_batch:
                if (anonymous_results!='batch' or cid or not pending or
                        any(c['owner']!='assistant' for c in pending)):
                    raise Reject('ambiguous_result_binding')
                anonymous_batch.append({'content':text(m.get('content')),'name':name})
                if len(anonymous_batch)==len(pending):
                    out.append({'role':'user','observation_kind':'tool','content':
                        '<recorded_tool_result_batch>\n'+json.dumps({'calls':pending,'observations':anonymous_batch},ensure_ascii=False,sort_keys=True)+'\n</recorded_tool_result_batch>'})
                    notes.append('anonymous_results_preserved_as_batch_without_per_call_pairing')
                    pending=[];anonymous_batch=[]
                continue
            c=matches[0];pending.remove(c)
            if c['owner']=='user':excluded+=1;continue
            bindings.append('explicit_id' if cid else 'unique_name_or_single_pending')
            out.append({'role':'tool','content':text(m.get('content')),'tool_call_id':c['id']});continue
        # Toucan serializes one parallel call batch as consecutive assistant
        # function_call records before its function results. Preserve all calls;
        # ambiguous result/name association still fails below (no positional guess).
        parallel_fragment=(source=='toucan' and role=='assistant' and calls and
                           pending and all(c['owner']=='assistant' for c in pending))
        if pending and not parallel_fragment:raise Reject('missing_results_before_next_message')
        value={'role':role,'content':text(m.get('content'))}
        if m.get('observation_kind')=='tool':value['observation_kind']='tool'
        if m.get('reasoning_content') is not None:value['reasoning_content']=text(m['reasoning_content'])
        converted=[]
        for j,c in enumerate(calls):
            owner=c.get('requestor',role)
            if owner!=role or owner not in ('user','assistant'):raise Reject('call_owner_mismatch')
            fn=c.get('function') or c
            name=fn.get('name');args=fn.get('arguments');cid=c.get('id') or f'source_call_{index}_{j}'
            if not name or cid in seen:raise Reject('invalid_call_identity')
            if not isinstance(args,(dict,str)):raise Reject('invalid_call_arguments')
            if isinstance(args,str):
                try:json.loads(args)
                except ValueError:raise Reject('invalid_call_arguments_json')
            seen.add(cid);pending.append({'id':cid,'name':name,'owner':owner})
            converted.append({'id':cid,'type':'function','function':{'name':name,'arguments':args if isinstance(args,str) else json.dumps(args,ensure_ascii=False)}})
        if role=='user' and calls:
            if source!='tau2':raise Reject('unexpected_user_tools')
            excluded+=1
            # tau2 routes a UserMessage with tool_calls to ENV, not AGENT.
            # Any accompanying simulator text is private to that action.
            if value['content']:notes.append('user_tool_action_text_excluded_from_agent_view')
            continue
        if converted:value['tool_calls']=converted
        # Adjacent model fragments belong to one emitted turn in this format.
        if role=='assistant' and out and out[-1]['role']=='assistant':
            previous=out[-1]
            for k in ('content','reasoning_content'):
                if value.get(k):previous[k]=previous.get(k,'')+value[k]
            if converted:previous.setdefault('tool_calls',[]).extend(converted)
            notes.append('adjacent_assistant_fragments_merged')
        else:out.append(value)
    # A recorded final model output can be replayed without a later tool result:
    # there is no next model request that could observe it. Retain it and label
    # the boundary; do not fabricate a tool response or claim task completion.
    if anonymous_batch:raise Reject('incomplete_anonymous_result_batch')
    if pending:
        if any(c['owner']!='assistant' for c in pending):raise Reject('trailing_private_user_call')
        notes.append('ends_after_model_call_no_next_request_or_invented_result')
    if source=='tau2':
        # Exact ordinary tau2 orchestrator initialization, not a model call.
        # Retain greeting as input history, but do not manufacture a request
        # before the user's first message. Other openers remain unclassified.
        for m in out:
            if m['role'] in ('system','developer'):continue
            if (m['role']=='assistant' and m['content']=='Hi! How can I help you today?'
                    and not m.get('tool_calls') and not m.get('reasoning_content')):
                m['bootstrap_history']=True
                notes.append('tau2_exact_default_greeting_retained_as_bootstrap_history')
            break
    if not any(m['role']=='user' and m['content'].strip() for m in out):raise Reject('missing_user_input')
    if not any(m['role']=='assistant' for m in out):raise Reject('missing_model_output')
    return {'schema_version':1,'source':source,'locator':locator,'group_id':group,
            'session_id':digest([source,locator]),'messages':out,'tools':tools,
            'conversion_notes':sorted(set(notes)),'result_binding':dict(collections.Counter(bindings)),
            'unobserved_terminal_call_ids':[c['id'] for c in pending],
            'excluded_private_user_events':excluded,'timing':{'kind':'unavailable','tool_wait_s':None},
            'qualification':'normalized_candidate_not_renderer_or_replay_accepted'}

def rows(path,limit):
    if path.suffix=='.parquet':
        import pyarrow.parquet as pq
        n=0
        for b in pq.ParquetFile(path).iter_batches(batch_size=16):
            for r in b.to_pylist():
                if n>=limit:return
                yield n,r;n+=1
    else:
        with path.open() as f:
            for n,line in enumerate(f):
                if n>=limit:return
                if len(line)>32*1024**2:raise Reject('oversized_record')
                yield n,json.loads(line)

