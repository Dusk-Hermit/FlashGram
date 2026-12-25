"""Optional live native NVMe binding. No fallback, automatic driver changes or reset.

An operator-supplied manifest must explicitly authorize resetting an exact BDF.
Never include that acknowledgement in the distributed example configuration.
"""

import ctypes as c
import hashlib
import json
import re
import socket
from dataclasses import dataclass
from pathlib import Path


def load_authorization(path):
    data = json.loads(Path(path).read_text())
    if (
        not isinstance(data, dict)
        or data.get("schema_version") != 1
        or data.get("enabled") is not True
    ):
        raise ValueError("native binding is disabled or has invalid schema")
    bdf = data.get("pci_bdf", "")
    if not re.fullmatch(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]", bdf):
        raise ValueError("native binding requires an exact PCI BDF")
    if data.get("acknowledge_controller_reset") != "RESET:" + bdf:
        raise ValueError("explicit exact-controller reset acknowledgement required")
    for name in ("libnvm_library", "device"):
        if not Path(data.get(name, "")).is_absolute():
            raise ValueError(f"{name} must be an absolute explicit path")
    if data.get(
        "libnvm_abi"
    ) != "ssd-gpu-dma:da5aadeac7390bc649dfec846506cf5efaf39128" or not re.fullmatch(
        r"[0-9a-f]{64}", data.get("libnvm_sha256", "")
    ):
        raise ValueError(
            "pinned original libnvm ABI and approved library SHA256 required; BaM ABI is different"
        )
    if not re.fullmatch(r"/dev/libnvm[0-9]+", data["device"]):
        raise ValueError("only the libnvm character device is allowed")
    for name in ("namespace_id", "first_lba", "lba_count", "gpu_id"):
        if type(data.get(name)) is not int or data[name] < 0:
            raise ValueError(f"invalid {name}")
    if (
        not isinstance(data.get("serial"), str)
        or not data["serial"].isascii()
        or any(ord(char) < 32 or ord(char) > 126 for char in data["serial"])
    ):
        raise ValueError("controller serial must be ASCII")
    if (
        not 0 < data["namespace_id"] < 2**32 - 1
        or data["lba_count"] < 2
        or data["first_lba"] + data["lba_count"] >= 2**64
    ):
        raise ValueError("invalid native namespace/read window")
    if (
        not isinstance(data.get("serial"), str)
        or not 1 <= len(data["serial"]) <= 20
        or data["serial"] != data["serial"].strip()
    ):
        raise ValueError("full trimmed controller serial is required")
    if (
        data.get("exclusive_controller") is not True
        or data.get("pcie_ordering_audited") is not True
    ):
        raise ValueError(
            "exclusive ownership and PCIe ordering audit acknowledgement required"
        )
    if data.get("visibility_protocol", "capability") not in ("capability", "gpu_peer_read", "gpu_direct_cqe"):
        raise ValueError("unknown native visibility_protocol")
    if data.get("visibility_protocol") == "gpu_direct_cqe":
        for key, low, high in (("queue_depth",1,512),("completion_batch",1,32),("stream_profile_capacity",0,65536)):
            if type(data.get(key)) is not int or not low <= data[key] <= high:
                raise ValueError(f"invalid streaming {key}")
        if data.get("queue_entries") != 1024:
            raise ValueError("streaming requires 1024 physical queue entries")
    return data


@dataclass(frozen=True)
class NativeDeviceBlocks:
    pointer: int
    result_pointer: int
    count: int
    block_stride: int = 1024


class NativeNvmeBinding:
    def __init__(self, authorization, *, owner_socket=None, rank=None, device=None, library=None, primary=None, depth_cap=None):
        data = load_authorization(authorization)
        if depth_cap is not None:
            if (owner_socket is None or data.get("visibility_protocol") != "gpu_direct_cqe"
                    or type(depth_cap) is not int or not 1 <= depth_cap <= data["queue_depth"]):
                raise ValueError("invalid managed native in-flight limit")
            data = dict(data, queue_depth=depth_cap)
        self.authorization = data
        with Path(data["libnvm_library"]).open("rb") as source:
            if (
                hashlib.file_digest(source, "sha256").hexdigest()
                != data["libnvm_sha256"]
            ):
                raise ValueError("libnvm library SHA256 mismatch")
        self.lib = c.CDLL(
            str(library or (Path(__file__).resolve().parents[1] / "build/libengram_native_nvme.so"))
        )
        if not all(
            hasattr(self.lib, name)
            for name in (
                "eg_nvme_open",
                "eg_nvme_visibility_mode",
                "eg_nvme_v2_enable",
                "eg_nvme_v2_wave",
                "eg_nvme_close",
            )
        ):
            raise RuntimeError(
                "build with --libnvm-include using the pinned original libnvm ABI"
            )
        p = c.c_void_p
        self.lib.eg_nvme_broker_error.restype = c.c_char_p
        self.lib.eg_nvme_open.argtypes = [c.c_char_p] * 5 + [
            c.c_int,
            c.c_uint,
            c.c_uint64,
            c.c_uint64,
        ]
        self.lib.eg_nvme_open.restype = p
        self.lib.eg_nvme_enqueue.argtypes = [
            p,
            p,
            c.c_uint,
            p,
            c.POINTER(p),
            c.POINTER(p),
        ]
        for name in ("eg_nvme_wait_ready", "eg_nvme_release_after"):
            getattr(self.lib, name).argtypes = [p, p]
        self.lib.eg_nvme_close.argtypes = [p]
        self.lib.eg_nvme_quiesce_close.argtypes = [p, c.c_char_p]
        self.owner_connection = None
        extra = []
        self.streaming = data.get("visibility_protocol") == "gpu_direct_cqe"
        self.stream_profile_capacity = data.get("stream_profile_capacity", 0)
        if self.streaming and owner_socket is None:
            raise ValueError("streaming requires managed controller ownership")
        peer_read = data.get("visibility_protocol") == "gpu_peer_read"
        opener = self.lib.eg_nvme_open_peer_read if peer_read else self.lib.eg_nvme_open
        opener.argtypes = self.lib.eg_nvme_open.argtypes
        opener.restype = p
        if owner_socket is not None:
            from engram_ssd.native_owner import json_line

            if (
                type(rank) is not int
                or rank < 0
                or type(device) is not int
                or device < 0
            ):
                raise ValueError("managed native needs explicit rank and device")
            connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            connection.settimeout(30)
            try:
                connection.connect(str(owner_socket))
                connection.sendall(
                    json.dumps({"pci_bdf": data["pci_bdf"], "rank": rank}).encode()
                    + b"\n"
                )
                ticket = json_line(connection)
                for key in (
                    "pci_bdf",
                    "serial",
                    "namespace_id",
                    "first_lba",
                    "lba_count",
                ):
                    if ticket.get(key) != data[key]:
                        raise ValueError("native owner ticket identity/window mismatch")
                if (
                    type(ticket.get("qid")) is not int
                    or not 1 <= ticket["qid"] < 65536
                    or type(ticket.get("mdts")) is not int
                    or ticket["mdts"] < 8192
                ):
                    raise ValueError("invalid native owner queue/MDTS ticket")
                connection.settimeout(None)
                self.owner_connection = connection
                extra = [connection.fileno(), ticket["qid"], ticket["mdts"]]
                opener = (self.lib.eg_nvme_open_managed_peer_read if peer_read
                          else self.lib.eg_nvme_open_managed)
                opener.argtypes = self.lib.eg_nvme_open.argtypes + [
                    c.c_int,
                    c.c_uint,
                    c.c_uint64,
                ]
                if self.streaming:
                    if ticket.get("queue_entries") != 1024:
                        raise ValueError("streaming owner queue geometry mismatch")
                    opener = self.lib.eg_nvme_open_managed_stream
                    opener.argtypes = self.lib.eg_nvme_open.argtypes + [c.c_int,c.c_uint,c.c_uint64,c.c_uint,c.c_uint,c.c_uint]
                    extra += [data["queue_depth"], data["completion_batch"], self.stream_profile_capacity]
                    if primary is not None:
                        opener = self.lib.eg_nvme_open_managed_sibling
                        opener.argtypes = self.lib.eg_nvme_open_managed_stream.argtypes + [p]
                        extra.append(primary.handle)
                opener.restype = p
            except BaseException:
                connection.close()
                raise
        self.handle = opener(
            *(
                data[k].encode()
                for k in (
                    "libnvm_library",
                    "device",
                    "pci_bdf",
                    "acknowledge_controller_reset",
                    "serial",
                )
            ),
            device if owner_socket is not None else data["gpu_id"],
            data["namespace_id"],
            data["first_lba"],
            data["lba_count"],
            *extra,
        )
        if not self.handle:
            if self.owner_connection is not None:
                self.owner_connection.close()
            raise RuntimeError(self.lib.eg_nvme_broker_error().decode())
        self.lib.eg_nvme_visibility_mode.argtypes = [c.c_void_p, c.POINTER(c.c_int)]
        visibility = c.c_int()
        self._check(self.lib.eg_nvme_visibility_mode(self.handle, c.byref(visibility)))
        modes = {0: "owner_ordered", 1: "stream_memop_flush", 4: "gpu_peer_read", 5: "gpu_direct_cqe"}
        if visibility.value not in modes or (peer_read and visibility.value != 4) or (self.streaming and visibility.value != 5):
            raise RuntimeError("native visibility protocol differs from authorization")
        self.visibility_mode = modes[visibility.value]

    def _open(self):
        if not self.handle:
            raise RuntimeError("native binding is closed")

    def _check(self, rc):
        if rc:
            raise RuntimeError(self.lib.eg_nvme_broker_error().decode())

    def enqueue_device(self, block_ids_pointer, count, *, stream=0):
        self._open()
        if not block_ids_pointer or type(count) is not int or not 1 <= count <= 63:
            raise ValueError("invalid native device block view")
        output, result = c.c_void_p(), c.c_void_p()
        self._check(
            self.lib.eg_nvme_enqueue(
                self.handle,
                block_ids_pointer,
                count,
                stream,
                c.byref(output),
                c.byref(result),
            )
        )
        return NativeDeviceBlocks(output.value, result.value, count)

    def enable_device_pipeline(self):
        """Select V2 once at initialization; never mix V1 leases and V2 waves."""
        self._open()
        from engram_ssd.v2 import PipelineView

        self.lib.eg_nvme_v2_enable.argtypes = [c.c_void_p]
        self.lib.eg_nvme_v2_wave.argtypes = [
            c.c_void_p,
            c.POINTER(PipelineView),
            c.c_int,
            c.c_int,
            c.c_void_p,
            c.c_int,
        ]
        self._check(self.lib.eg_nvme_v2_enable(self.handle))

    def enqueue_pipeline(self, pipeline, *, stream=0):
        from engram_ssd.v2 import StreamView
        self._open()
        view = StreamView()
        if pipeline.record_format == "deepseek_fp8":
            pipeline.lib.eg_v2_stream_view.argtypes = [c.c_void_p,c.c_uint64,c.POINTER(StreamView)]
            pipeline.check(pipeline.lib.eg_v2_stream_view(pipeline.handle,getattr(pipeline,"layer_id",0),c.byref(view)))
            self.lib.eg_nvme_v2_stream.argtypes = [c.c_void_p,c.POINTER(StreamView),c.c_void_p]
            self._check(self.lib.eg_nvme_v2_stream(self.handle,c.byref(view),stream))
        else:
            width = c.c_int()
            pipeline.lib.eg_v3_stream_view.argtypes = [c.c_void_p,c.c_uint64,c.POINTER(StreamView),c.POINTER(c.c_int)]
            pipeline.check(pipeline.lib.eg_v3_stream_view(pipeline.handle,getattr(pipeline,"layer_id",0),c.byref(view),c.byref(width)))
            if width.value != pipeline.record_bytes or width.value not in (160,192,256,320):
                raise ValueError("native generic-record ABI width mismatch")
            self.lib.eg_nvme_v3_stream.argtypes = [c.c_void_p,c.POINTER(StreamView),c.c_int,c.c_void_p]
            self._check(self.lib.eg_nvme_v3_stream(self.handle,c.byref(view),width.value,stream))

    def reset_stream_profile(self):
        self._open()
        self.lib.eg_nvme_stream_profile_reset.argtypes=[c.c_void_p]
        self._check(self.lib.eg_nvme_stream_profile_reset(self.handle))

    def stream_snapshot(self):
        """Quiescent diagnostic RPC only; never in the inference critical path."""
        self._open()
        names = "calls submitted completed bytes rows sq_doorbells cq_doorbells high_water error".split()
        fields = "layer dispatch phase start first_submit first_cq end consume_ns submitted completed bytes rows sq_doorbells cq_doorbells error".split()
        totals=(c.c_uint64*len(names))(); records=(c.c_uint64*(len(fields)*self.stream_profile_capacity))(); count=c.c_uint64()
        self.lib.eg_nvme_stream_snapshot.argtypes=[c.c_void_p,c.c_void_p,c.c_void_p,c.POINTER(c.c_uint64),c.c_uint]
        self._check(self.lib.eg_nvme_stream_snapshot(self.handle,totals,records,c.byref(count),self.stream_profile_capacity))
        return {"totals":dict(zip(names,totals)),"record_count":count.value,
                "records":[dict(zip(fields,records[i*len(fields):(i+1)*len(fields)])) for i in range(min(count.value,self.stream_profile_capacity))],
                "profile_overflow":count.value>self.stream_profile_capacity,"timestamp_unit":"ns GPU globaltimer"}

    def enqueue_sector_wave(self, view, begin, disk, *, stream=0, retries=0):
        """GPU descriptor/count -> SQE/MMIO/CQ -> GPU staging, no host wait/D2H."""
        self._open()
        self._check(
            self.lib.eg_nvme_v2_wave(
                self.handle, c.byref(view), begin, disk, stream, retries
            )
        )

    def wait_io_done(self, *, stream=0):
        self._open()
        self._check(self.lib.eg_nvme_wait_ready(self.handle, stream))
        # Consumer must test Result.error==0 on GPU before touching payload.

    def release_after(self, *, stream=0):
        self._open()
        self._check(self.lib.eg_nvme_release_after(self.handle, stream))

    def close(self):
        if self.handle:
            self._check(self.lib.eg_nvme_close(self.handle))
            self.handle = None
            if getattr(self, "owner_connection", None) is not None:
                self.owner_connection.close()
                self.owner_connection = None

    def quiesce_close(self, *, acknowledge_controller_reset):
        self._open()
        self._check(
            self.lib.eg_nvme_quiesce_close(
                self.handle, acknowledge_controller_reset.encode()
            )
        )
        self.handle = None
