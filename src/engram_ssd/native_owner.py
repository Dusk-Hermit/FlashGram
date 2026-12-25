"""Experiment-only NVMe admin owner; no steady-state IO/data forwarding.

Unix RPC is used only for initialization and normal queue deletion. CUDA buffer
ownership remains in workers. Abrupt worker/context death is NOT made safe by
this protocol. No daemon auto-reset, retry or automatic driver binding occurs.
"""

import argparse
import ctypes as c
import hashlib
import json
import os
import socket
import struct
import threading
from pathlib import Path

from .native_nvme import load_authorization


def receive(sock, n):
    out = bytearray()
    while len(out) < n:
        part = sock.recv(n - len(out))
        if not part:
            if not out:
                return None
            raise EOFError("truncated owner request")
        out.extend(part)
    return bytes(out)


def json_line(sock):
    data = bytearray()
    while len(data) < 8192:
        part = sock.recv(1)
        if not part:
            raise EOFError("owner handshake disconnected")
        if part == b"\n":
            return json.loads(data)
        data.extend(part)
    raise ValueError("owner handshake too large")


class Controller:
    def __init__(self, authorization, clients):
        self.data = load_authorization(authorization)
        self.clients = {int(r): q for r, q in clients.items()}
        if (
            not self.clients
            or len(set(self.clients.values())) != len(self.clients)
            or any(
                type(q) is not int or not 1 <= q < 65536 for q in self.clients.values()
            )
        ):
            raise ValueError("invalid controller queue assignments")
        with Path(self.data["libnvm_library"]).open("rb") as source:
            if (
                hashlib.file_digest(source, "sha256").hexdigest()
                != self.data["libnvm_sha256"]
            ):
                raise ValueError("owner libnvm SHA256 mismatch")
        self.lib = c.CDLL(
            str(Path(__file__).resolve().parents[1] / "build/libengram_native_nvme.so")
        )
        self.lib.eg_nvme_broker_error.restype = c.c_char_p
        self.lib.eg_nvme_owner_open.argtypes = [c.c_char_p] * 5 + [
            c.c_uint,
            c.c_uint64,
            c.c_uint64,
            c.c_uint,
            c.POINTER(c.c_uint64),
        ]
        self.lib.eg_nvme_owner_open.restype = c.c_void_p
        self.lib.eg_nvme_owner_rpc.argtypes = [
            c.c_void_p,
            c.c_uint,
            c.c_uint64,
            c.c_uint,
            c.c_uint,
        ]
        self.lib.eg_nvme_owner_close.argtypes = [c.c_void_p]
        mdts = c.c_uint64()
        d = self.data
        self.handle = self.lib.eg_nvme_owner_open(
            *(
                d[k].encode()
                for k in (
                    "libnvm_library",
                    "device",
                    "pci_bdf",
                    "acknowledge_controller_reset",
                    "serial",
                )
            ),
            d["namespace_id"],
            d["first_lba"],
            d["lba_count"],
            max(self.clients.values()),
            c.byref(mdts),
        )
        if not self.handle:
            raise RuntimeError(self.lib.eg_nvme_broker_error().decode())
        self.mdts = mdts.value
        self.lock = threading.Lock()
        self.active = set()
        self.failed = False

    def close(self):
        if self.active or self.failed:
            raise RuntimeError(
                "owner has active/uncertain workers; explicit operator quiesce required"
            )
        if self.handle:
            if self.lib.eg_nvme_owner_close(self.handle):
                raise RuntimeError(self.lib.eg_nvme_broker_error().decode())
            self.handle = None


def validate_operation(qid, created, request, queue_entries=64):
    """Allow only this client's exact fixed-depth queue lifecycle, never IO."""
    if queue_entries not in (64,1024):
        raise ValueError("unsupported owner queue geometry")
    op, prp, dw10, dw11 = request
    if op in (1, 5):
        if prp == 0 or prp % 4096 or dw10 != ((queue_entries-1) << 16) | qid:
            raise ValueError("invalid queue DMA address/depth/ID")
        expected = 1 if op == 5 else (qid << 16) | 1
        if dw11 != expected or op in created or (op == 1 and 5 not in created):
            raise ValueError("invalid queue association/order")
    elif op in (0, 4):
        target = 1 if op == 0 else 5
        if (
            prp
            or dw10 != qid
            or dw11
            or target not in created
            or (op == 4 and 1 in created)
        ):
            raise ValueError("invalid queue deletion/order")
    else:
        raise ValueError("owner does not forward IO commands")


def serve(config, *, acknowledge=False):
    if not acknowledge:
        raise ValueError("--acknowledge-configured-controller-resets required")
    data = json.loads(Path(config).read_text())
    path = Path(data["socket"])
    if not path.is_absolute() or path.exists():
        raise ValueError("owner socket must be an unused absolute path")
    # Private directory permissions protect the initialization control channel.
    if path.parent.stat().st_uid != os.getuid() or path.parent.stat().st_mode & 0o077:
        raise ValueError("owner socket needs a user-owned mode-0700 directory")
    controllers = {}
    threads = []
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        for entry in data["controllers"]:
            controller = Controller(entry["authorization"], entry["clients"])
            bdf = controller.data["pci_bdf"]
            if bdf in controllers:
                controller.close()
                raise ValueError("duplicate controller owner")
            controllers[bdf] = controller
        server.bind(str(path))
        os.chmod(path, 0o600)
        server.listen()

        def worker(connection, hello):
            controller = None
            created = set()
            registered = False
            try:
                controller = controllers[hello["pci_bdf"]]
                rank = hello["rank"]
                with controller.lock:
                    if rank in controller.active or controller.failed:
                        raise ValueError("duplicate or unavailable owner client")
                    qid = controller.clients[rank]
                    controller.active.add(rank)
                    registered = True
                ticket = {
                    k: controller.data[k]
                    for k in (
                        "pci_bdf",
                        "serial",
                        "namespace_id",
                        "first_lba",
                        "lba_count",
                    )
                }
                connection.sendall(
                    json.dumps(ticket | {"qid": qid, "mdts": controller.mdts,"queue_entries":controller.data.get("queue_entries",64)}).encode()
                    + b"\n"
                )
                while raw := receive(connection, 32):
                    request = struct.unpack("<4Q", raw)
                    validate_operation(qid, created, request, controller.data.get("queue_entries",64))
                    with controller.lock:
                        result = controller.lib.eg_nvme_owner_rpc(
                            controller.handle, *request
                        )
                    if result:
                        controller.failed = True
                        connection.sendall(struct.pack("<Q", 1))
                        raise RuntimeError(
                            controller.lib.eg_nvme_broker_error().decode()
                        )
                    op = request[0]
                    if op in (1, 5):
                        created.add(op)
                    else:
                        created.remove(1 if op == 0 else 5)
                    connection.sendall(struct.pack("<Q", 0))
                if created:
                    raise RuntimeError("worker disconnected with live DMA queues")
            except Exception as error:
                if controller is not None and created:
                    controller.failed = True
                print(
                    json.dumps(
                        {
                            "event": "owner_client_error",
                            "error": str(error),
                            "hello": hello,
                        }
                    ),
                    flush=True,
                )
            finally:
                if registered:
                    with controller.lock:
                        controller.active.discard(hello["rank"])
                connection.close()

        print(json.dumps({"event": "owner_ready", "socket": str(path)}), flush=True)
        while True:
            connection, _ = server.accept()
            hello = json_line(connection)
            if hello.get("op") == "status":
                idle = not any(t.is_alive() for t in threads) and not any(
                    v.active or v.failed for v in controllers.values()
                )
                connection.sendall(
                    json.dumps({"ok": True, "idle": idle}).encode() + b"\n"
                )
                connection.close()
                continue
            if hello.get("op") == "shutdown":
                # Worker threads must have finished deleting queues first.
                if any(t.is_alive() for t in threads) or any(
                    v.active or v.failed for v in controllers.values()
                ):
                    connection.sendall(b'{"error":"active or uncertain clients"}\n')
                    connection.close()
                    continue
                connection.sendall(b'{"ok":true}\n')
                connection.close()
                break
            thread = threading.Thread(target=worker, args=(connection, hello))
            thread.start()
            threads.append(thread)
        for thread in threads:
            thread.join()
    finally:
        server.close()
        for controller in controllers.values():
            controller.close()
        if path.exists():
            path.unlink()
