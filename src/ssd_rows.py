"""Rank-local raw lookup on the serialized FlashGram SSD stream."""
import json
import os
from pathlib import Path

import torch
import provider

stores = {}
def task():
    return json.loads(Path(os.environ['CH6_TASK']).read_text())


class Rows:
    def __init__(self, block, lo, hi, fmt, capacity):
        from vllm.distributed import get_tp_group
        tp = get_tp_group()
        self.lo, self.hi = lo, hi
        self.p, self.io, self.meta, _ = provider.setup(block, lo, hi, tp.rank_in_group, tp.world_size, capacity, fmt)
        self.stream = torch.cuda.Stream()
        self.p.front_reads = torch.zeros(1, device=self.p.device, dtype=torch.int64)
        self.p.tail_lba = self.meta['first_lba'] + 4 * task()['media']['blocks'][str(block)]['groups']
        if block in stores:
            raise ValueError(f'duplicate lookup provider for block {block}')
        stores[block] = self

    def read(self, ids):
        # Upstream callers can run on different CUDA streams. Serialize reuse of this
        # planner's scratch and attach the result lifetime to the consuming stream.
        caller = torch.cuda.current_stream()
        self.stream.wait_stream(caller)
        with torch.cuda.stream(self.stream):
            rows = ids.to(torch.int64).reshape(-1).contiguous().clone()
            n = rows.numel()
            raw = torch.empty((n, self.p.record_bytes), device=ids.device, dtype=torch.uint8)
            if n:
                handle = self.stream.cuda_stream
                self.p.mask_ownership(rows.data_ptr(), n, self.lo, self.hi, stream=handle)
                count = torch.full((1,), n, device=ids.device, dtype=torch.int32)
                self.p.submit_device(rows.data_ptr(), count.data_ptr(), self.io, stream=handle,
                                     output=raw.data_ptr(), references=n, raw_output=True)
                self.p.assert_success_device(stream=handle)
            ids.record_stream(self.stream)
        caller.wait_stream(self.stream)
        raw.record_stream(caller)
        return raw.view(*ids.shape, self.p.record_bytes)


def bf16_values(raw):
    # Decode the staged BF16 row bytes.
    return torch.nan_to_num(raw.view(torch.bfloat16), nan=0., posinf=0., neginf=0.).clamp_(-4,4)


