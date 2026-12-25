"""No model downloads, networking or calls to the CUDA driver."""
from pathlib import Path
import sys, tempfile, json, hashlib
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'src'),str(root/'experiments')]
from engram_ssd.agent_trace_compile import compile_session
from engram_ssd.agent_replay_client import turn_prompt
from engram_ssd.corpus_preparation import top_rows
from load_window import unpack
import plan, inputs, reuse, write23
from prepare import write

class Toy:
    def render(self,messages,tools,generation):
        return [int(y) for m in messages for y in m['content']]
record=dict(session_id='s',source='toy',group_id='g',locator={},
            messages=[dict(role=r,content=v) for r,v in zip(
                ['user','assistant','tool','assistant'],['12','34','5','67'])])
s,_=compile_session(record,Toy(),max_model_len=7,tool_wait_seconds=.05)
assert s['prompt']==[1,2] and s['turns'][1]['trace']==[6,7]
assert s['turns'][1]['wait_seconds']==.05
assert turn_prompt([1,2,3,4],s['turns'][1])==[1,2,3,4,5]
assert len(unpack(s,6)['turns'])==1 and len(unpack(s,7)['turns'])==2
assert turn_prompt([1],dict(prompt_tokens=[2],context_reason='rerender'))==[2]
assert list(top_rows([4,5,5,3],2))==[1,2]
assert np.array_equal(next(write23.weights(dict(seed=711,block=2),13,160)),
                      next(write23.weights(dict(seed=711,block=2),20,160))[:13])
counts,n=reuse.measure(np.tile(np.arange(24),(4,1)),np.array([0,1,0,1]),np.zeros(24,'u1'))
assert n==2 and list(counts[1,0])==[48,24,24] and list(counts[2,0])==[48,24,24]
cases=plan.cases()
assert len(cases)==179
for k,x in cases.items():
    t=plan.options(x)
    assert t['profile']==k.startswith('C')
    if t['backend']=='native':assert t['engine_contract']==dict(queues_per_gpu=2,qd_per_queue=128)
    if t['backend']=='gds':assert json.loads(Path(t['gds_config']).read_text())['execution']['max_io_threads']==32
with tempfile.TemporaryDirectory() as tmp:
    base=Path(tmp)
    write(base/'ref.json',dict(blocks={'2':{},'15':{}}))
    write(base/'checks.json',[{} for _ in range(8)])
    args=dict(reference=base/'ref.json',params={'2':{},'15':{}},checks=base/'checks.json',input_dir=base)
    t=plan.stage(['A001','A002'],args,base/'job')
    assert t['todo']==['open-swe/16','open-swe/32'] and t['media'] is None
    assert hashlib.sha256((base/'job/model/config.json').read_bytes()).hexdigest()=='8825968ef217e417a284c38d8adebc03cda0031626c8c62bcfbcd0c096838a51'
    point=next(i for i,row in cases.items() if row['model']=='Qwen3-30B-A3B' and row['path']=='hbm')
    plan.stage([point],args,base/'medium')
    assert hashlib.sha256((base/'medium/model/config.json').read_bytes()).hexdigest()=='26d327b8d8ed766c02e7f9cd28aa1e657e76a0e13296a1f182af2e6115eaaac0'
    write(base/'open-swe.json',[])
    args.pop('checks')
    probe=plan.stage(['A001'],args,base/'probe',verify=True)
    assert probe['validation_only'] and probe['checks'] is None
    assert Path(probe['samples']).name=='open-swe.json'
print('PASS synthetic multi-turn replay, temporal reuse, ranking, weights and service options')
import cohorts, render
from load_window import cohort
from prepare import split
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    src=root/'toy.jsonl'
    src.write_text(json.dumps(dict(repo='project',instance_id='sample',messages=[
        dict(role='user',content='12'),dict(role='assistant',content='34')]))+'\n')
    render.renderer=Toy()
    report=cohorts.compile_records([src],'generic','open-swe',root)
    part=split('open-swe','repository:project')
    assert report['accepted'][part]==1,report
    entries=cohort(root,'generic',['open-swe'],part,711)
    assert unpack(entries[0][1])['turns'][0]['trace']==[3,4]
print('PASS local source normalization, split and token archive readback')
