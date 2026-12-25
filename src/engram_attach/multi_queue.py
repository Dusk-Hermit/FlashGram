"""One or two independently owned SQ/CQ pairs on the rank's Green Context."""

import ctypes as c
import json
import os

LOOP_FIELDS = ("submit_ns", "sq_ring_ns", "cq_probe_ns", "cq_ring_ns", "backoff_ns",
               "polls", "empty_polls", "backoffs", "depth_at_poll_sum", "peak")

from engram_ssd.v2 import NativeDeviceIo, StreamView


def merge_dispatch(records, qids, smids):
    first = records[0]
    for key in ("layer", "dispatch", "phase"):
        if any(r[key] != first[key] for r in records):
            raise ValueError("queues disagree on the profiled dispatch")
    counts = [r["submitted"] for r in records]
    if any(r["completed"] != n or r["error"] for r, n in zip(records, counts)):
        raise ValueError("incomplete native partition")
    if len(counts) == 2 and counts[0] - counts[1] not in (0, 1):
        raise ValueError("native READ stripe count mismatch")
    merged = dict(first)
    for key in (
        "submitted",
        "completed",
        "rows",
        "bytes",
        "sq_doorbells",
        "cq_doorbells",
        "consume_ns",
    ):
        merged[key] = sum(r[key] for r in records)
    merged["start"] = min(r["start"] for r in records)
    merged["end"] = max(r["end"] for r in records)
    for key in ("first_submit", "first_cq"):
        merged[key] = min((r[key] for r in records if r["submitted"]), default=0)
    merged["queues"] = [
        dict(qid=q, smid=s, **r) for q, s, r in zip(qids, smids, records, strict=True)
    ]
    return merged


class TopologyIo(NativeDeviceIo):
    def __init__(self, authorization, device, socket, rank, queues, clients):
        from engram_ssd.native_nvme import load_authorization

        from engram_ssd.native_nvme import NativeNvmeBinding
        self.device = device
        self.data = [load_authorization(authorization)]
        self.bindings = []
        self.qids = []
        self.pool_info = []
        self.controller_streams = None
        self.supports_streaming = True
        if queues not in (1, 2):
            raise ValueError("unsupported queue count")
        cap_options = {}
        if "ENGRAM_QD_CAPS" in os.environ:
            limits = json.loads(os.environ["ENGRAM_QD_CAPS"])
            if queues != 1 or len(limits) != 8 or not 0 <= rank < 8:
                raise ValueError("rank limits require eight single-queue ranks")
            cap_options["depth_cap"] = limits[rank]
        try:
            for k in range(queues):
                client = rank + k * 8
                binding = NativeNvmeBinding(
                    authorization,
                    owner_socket=socket,
                    rank=client,
                    device=device,
                    library=os.environ["ENGRAM_TOPOLOGY_LIBRARY"],
                    primary=self.bindings[0] if k else None,
                    **cap_options,
                )
                self.bindings.append(binding)
                binding.enable_device_pipeline()
                actual = c.c_uint()
                api = binding.lib
                api.eg_nvme_topology_enable.argtypes = [c.c_void_p, c.POINTER(c.c_uint)]
                binding._check(
                    api.eg_nvme_topology_enable(binding.handle, c.byref(actual))
                )
                if actual.value != clients[str(client)]:
                    raise RuntimeError("physical queue ID differs from rank assignment")
                if queues == 2:
                    api.eg_nvme_exclusive_sm.argtypes = [c.c_void_p]
                    binding._check(api.eg_nvme_exclusive_sm(binding.handle))
                self.qids.append(actual.value)
                if "ENGRAM_POOL_STUDY" in os.environ:
                    fields = ("mapped_bytes", "mapped_pages", "page_bytes", "slot_stride_512",
                              "credit_limit", "ring_entries")
                    values = (c.c_uint64 * len(fields))()
                    query = api.eg_nvme_stream_pool_info
                    query.argtypes = [c.c_void_p, c.POINTER(c.c_uint64), c.c_uint]
                    binding._check(query(binding.handle, values, len(fields)))
                    self.pool_info.append(dict(zip(fields, values, strict=True)))
            api.eg_nvme_stream_topology.argtypes = [
                c.c_void_p,
                c.c_void_p,
                c.POINTER(StreamView),
                c.c_int,
                c.c_void_p,
            ]
            self.api = api
        except BaseException:
            self.close()
            raise

    def enqueue_pipeline(self, pipeline, view, stream):
        result = StreamView()
        width = c.c_int()
        pipeline.lib.eg_v3_stream_view.argtypes = [
            c.c_void_p,
            c.c_uint64,
            c.POINTER(StreamView),
            c.POINTER(c.c_int),
        ]
        pipeline.check(
            pipeline.lib.eg_v3_stream_view(
                pipeline.handle,
                getattr(pipeline, "layer_id", 0),
                c.byref(result),
                c.byref(width),
            )
        )
        if width.value != pipeline.record_bytes or width.value not in (160, 192, 256, 320):
            raise ValueError(
                "native topology requires the validated raw record width"
            )
        first = self.bindings[0]
        second = self.bindings[1].handle if len(self.bindings) == 2 else None
        first._check(
            self.api.eg_nvme_stream_topology(
                first.handle, second, c.byref(result), width, stream
            )
        )

    def reset_stream_profile(self):
        for b in self.bindings:
            b.reset_stream_profile()

    def stream_snapshot(self):
        queues = [b.stream_snapshot() for b in self.bindings]
        n = queues[0]["record_count"]
        if any(q["record_count"] != n or q["profile_overflow"] for q in queues):
            raise ValueError("incomplete native per-queue profile")
        smids = []
        for index, (binding, queue) in enumerate(zip(self.bindings, queues, strict=True)):
            if self.pool_info:
                for r in queue["records"]:
                    r["dma_pool"] = self.pool_info[index]
            if "ENGRAM_QD_VARIANT" in os.environ:
                variant = binding.lib.eg_nvme_qd_variant()
                if variant != int(os.environ["ENGRAM_QD_VARIANT"]):
                    raise RuntimeError("rank loaded unexpected diagnostic kernel")
                for r in queue["records"]:
                    r["qd_variant"] = variant
                if variant == 6:
                    for i, record in enumerate(queue["records"]):
                        record["progress_index"] = i
                if variant == 4:
                    count = len(LOOP_FIELDS)
                    buf = (c.c_uint64 * (count*n))()
                    api = binding.lib.eg_nvme_qd_loops
                    api.argtypes = [c.c_void_p, c.POINTER(c.c_uint64), c.c_uint, c.c_uint]
                    binding._check(api(binding.handle, buf, n, count))
                    for i, r in enumerate(queue["records"]):
                        r["loop_stats"] = dict(zip(LOOP_FIELDS, buf[i*count:(i+1)*count], strict=True))
            ids = (c.c_uint * n)()
            binding.lib.eg_nvme_topology_smids.argtypes = [
                c.c_void_p,
                c.POINTER(c.c_uint),
                c.c_uint,
            ]
            binding._check(binding.lib.eg_nvme_topology_smids(binding.handle, ids, n))
            smids.append(ids)
        return dict(
            record_count=n,
            profile_overflow=False,
            # Sum of independent maxima is an upper bound.
            totals={"high_water": sum(q["totals"]["high_water"] for q in queues)},
            records=[
                merge_dispatch(
                    [q["records"][i] for q in queues],
                    self.qids,
                    [ids[i] for ids in smids],
                )
                for i in range(n)
            ],
        )
