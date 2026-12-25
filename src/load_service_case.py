import json
import os
import signal
import socket
import sys
import time
from pathlib import Path
from engram_ssd.service import ServiceManager,LaunchSpec,request
from engram_ssd.gpu_occupancy import assert_idle
from protocol import write

HERE=Path(__file__).resolve().parent


def run(job):
    from runtime_guard import check_runtime
    check_runtime(job)
    t=json.loads((job/'load-task.json').read_text())
    with socket.socket() as s:
        s.bind(('127.0.0.1',0));port=s.getsockname()[1]
    model='flashgram-'+t['family']
    env=dict(os.environ,VLLM_SERVER_DEV_MODE='1',VLLM_USE_BREAKABLE_CUDAGRAPH='1',CH6_TASK=str(job/'load-task.json'),
             ENGRAM_ATTACH_REQUIRE_NORMAL='1',ENGRAM_ATTACH_CONFIG=str(job/'engram.json'))
    if t['backend']=='gds':
        from engram_ssd.gds_runtime import pinned_environment
        env=pinned_environment(env,t['gds_config'],Path(env['CUDA_HOME']))
    if t['backend']!='hbm':env['ENGRAM_ATTACH_MEDIA']=str(job/'media.json')
    else:env.pop('ENGRAM_ATTACH_MEDIA',None)
    cmd=[sys.executable,str(HERE/'replay035_server.py'),'--no-numa-bind','--model',t['checkpoint'],
         '--served-model-name',model,'--host','127.0.0.1','--port',str(port),'--shutdown-timeout','60',
         '--load-format','dummy','--dtype','bfloat16','--seed','17','--skip-tokenizer-init',
         '--enable-trace-replay','--enable-per-request-metrics','--generation-config','vllm','--language-model-only',
         '--enable-prefix-caching','--enable-prompt-tokens-details','--tensor-parallel-size','8','--distributed-executor-backend','mp',
         '--max-model-len',str(t['context']),'--max-num-batched-tokens','8192','--max-num-seqs',str(max(t['scan_concurrencies'])),
         '--worker-cls','formal_worker.FormalWorker','--compilation-config',
         json.dumps(dict(mode=3,backend='inductor',cudagraph_mode='PIECEWISE',use_breakable_cudagraph=True,
                         prefill_cudagraph_capture_token_sizes=[128,512,1024,2048,4096,8192]))]
    if t['family']!='generic':
        cmd+=['--engram-config',json.dumps(dict(cpu_offload=False,disk_offload=False,dp_shared_memory=False,embedding_across_dp=False))]
    if t['family']=='hy':cmd+=['--attention-backend','TRITON_MLA_SPARSE','--block-size','64']
    write(job/'launch.json',dict(command=cmd,python=sys.executable,source='0.35.0rc2'))
    (job/'logs').mkdir(exist_ok=True)
    manager=ServiceManager(job,job/'launch.json')
    issues=[]
    class BudgetExpired(BaseException): pass
    def expire(signum,frame):raise BudgetExpired()
    signal.signal(signal.SIGALRM,expire)
    signal.setitimer(signal.ITIMER_REAL,max(.01,t['deadline']-time.time()-145))
    if t.get('gate') or t.get('seconds') not in (120,240):raise ValueError('invalid plan')
    if not t.get('validation_only') and len(t['checks'])!=8:raise ValueError('missing validation signatures')
    if t['profile']:
        cmd+=['--scheduler-cls','sync_batch.AlignedScheduler']
        write(job/'launch.json',dict(command=cmd,python=sys.executable,source='0.35.0rc2'))
    try:
        assert_idle(list(range(8)))
        manager.start(LaunchSpec(cmd,env,model,port,min(1200,max(1,t['deadline']-time.time()-150)),
                                 str(job),shutdown_timeout=60,worker_shutdown_timeout=45,token_replay_probe=True),job)
        if t.get('validation_only'):
            from five_seconds import check,samples
            from reuse531 import signatures
            probe=check(t,job,port,model,samples(t))
            write(job/'checks.json',signatures(probe['after'],t))
            write(job/'validation.json',dict(status=probe['status'],concurrency=probe['concurrency']))
            return 0
        from measure import execute_formal
        execute_formal(t,job,port,model)
        for key in t['todo']:
            result=job/(key.replace('/','-')+'.json')
            if not result.exists() or json.loads(result.read_bytes()).get('status')!='pass':
                raise RuntimeError('Incomplete measurement: '+key)
        return 0
    except BudgetExpired:
        write(job/'stages.json',dict(status='deadline'))
        return 1
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
        manager.stop(grace=65)
        assert_idle(list(range(8)))
        write(job/'shutdown.json',dict(status='owned_tree_exited'))
if __name__=='__main__':sys.exit(run(Path(sys.argv[1]).resolve()))
