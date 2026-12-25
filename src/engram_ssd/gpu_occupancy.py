"""Physical GPU occupancy snapshots; never signal another process."""

import csv
import io
import subprocess
import time


def snapshot(ids):
    def query(fields, kind):
        return subprocess.check_output(
            ["nvidia-smi", f"--query-{kind}={fields}", "--format=csv,noheader,nounits"],
            text=True,
            timeout=30,
        )

    devices = {}
    for row in csv.reader(io.StringIO(query("index,uuid,name", "gpu"))):
        if not row:
            continue
        index, uuid, name = [v.strip() for v in row]
        devices[int(index)] = {"index": int(index), "uuid": uuid, "name": name}
    if any(gpu not in devices for gpu in ids):
        raise ValueError("requested physical GPU index is absent")
    owners = {devices[gpu]["uuid"]: gpu for gpu in ids}
    processes = []
    for row in csv.reader(
        io.StringIO(query("gpu_uuid,pid,process_name", "compute-apps"))
    ):
        if not row or row == ["No running processes found"]:
            continue
        uuid, pid, name = [v.strip() for v in row]
        if uuid not in owners:
            if uuid.startswith("MIG-"):
                raise ValueError(
                    "MIG process cannot be mapped to a physical GPU safely"
                )
            continue
        processes.append(
            {"gpu": owners[uuid], "gpu_uuid": uuid, "pid": int(pid), "process": name}
        )
    return {"devices": [devices[g] for g in ids], "processes": processes}


def assert_idle(ids, *, receipt=None, timeout=15, poll=1):
    from .lab_report import write_json

    deadline = time.monotonic() + timeout
    attempts = []
    while True:
        state = snapshot(ids)
        attempts.append(state)
        if receipt is not None:
            write_json(receipt, {"snapshots": attempts, "signals_sent": False})
        if not state["processes"]:
            return state
        if time.monotonic() >= deadline:
            raise ValueError(
                f"selected GPUs still have {len(state['processes'])} active processes"
            )
        time.sleep(min(poll, max(0, deadline - time.monotonic())))
