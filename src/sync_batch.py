"""Only for fixed-step timing. Let every prompt reach its final token before releasing the decode."""
import json,os,time
from pathlib import Path
from vllm.v1.core.sched.async_scheduler import AsyncScheduler

class AlignedScheduler(AsyncScheduler):
    def schedule(self,*a,**kw):
        held=[]
        if self.running:
            sync=Path(os.environ['CH6_TASK']).parent/'shape.json'
            dims=json.loads(sync.read_bytes())['shape']
            if dims and dims[0]=='decode' and dims[1]>1:
                ready=[r for r in self.running if r.num_computed_tokens==dims[3] and r.num_prompt_tokens==dims[3]]
                if ready and len(ready)<dims[1]:
                    key=tuple(sorted(r.request_id for r in ready))
                    if getattr(self,'_waiting',None)!=key:
                        self._waiting=key
                        self._since=time.monotonic()
                    if time.monotonic()-self._since<40 and not any(r.num_preemptions for r in self.running):
                        for r in ready:
                            held.append((r,r.next_decode_eligible_step))
                            r.next_decode_eligible_step=self.current_step+2
        try:return super().schedule(*a,**kw)
        finally:
            for r,old in held:r.next_decode_eligible_step=old
