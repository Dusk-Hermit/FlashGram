"""Profile the scheduler steps of one explicitly identified HTTP prefill."""
import torch
from vllm.v1.worker.gpu_worker import Worker


class ChunkWorker(Worker):
    def chunk_start(self, prompt):
        self.prompt = prompt
        self.req = None
        self.samples = []
        return self.rank

    def execute_model(self, scheduler_output):
        if getattr(self, 'prompt', None) is None:
            return super().execute_model(scheduler_output)
        before = {}
        for new in scheduler_output.scheduled_new_reqs:
            if new.prompt_token_ids is not None and list(new.prompt_token_ids) == self.prompt:
                if self.req is not None and self.req != new.req_id:
                    raise ValueError('ambiguous probe request')
                self.req = new.req_id
                before[new.req_id] = new.num_computed_tokens
        work = scheduler_output.num_scheduled_tokens
        n = work.get(self.req, 0)
        if not n:
            return super().execute_model(scheduler_output)
        cached = scheduler_output.scheduled_cached_reqs
        before.update(zip(cached.req_ids, cached.num_computed_tokens))
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        result = super().execute_model(scheduler_output)
        end.record()
        self.samples.append((before[self.req], n, len(work), start, end))
        return result

    def chunk_stop(self):
        self.prompt = None
        torch.cuda.synchronize()
        return dict(rank=self.rank, request=self.req, steps=[
            [pos,n,active,a.elapsed_time(b)] for pos,n,active,a,b in self.samples])
