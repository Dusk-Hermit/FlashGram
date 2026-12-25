"""Atomic build publication: never truncate a library mapped by a running worker."""

import fcntl
import hashlib
import os
import subprocess
from pathlib import Path


def snapshot(paths):
    return {
        Path(path): hashlib.sha256(Path(path).read_bytes()).digest() for path in paths
    }


def atomic_compile(command, output, expected):
    output = Path(output)
    output.parent.mkdir(exist_ok=True)
    temporary = output.with_name(f".{output.name}.{os.getpid()}.building")
    with output.with_name(output.name + ".build.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            if snapshot(expected) != expected:
                raise RuntimeError("sources changed before build; retry")
            subprocess.run([*command, "-o", str(temporary)], check=True)
            if snapshot(expected) != expected:
                raise RuntimeError(
                    "sources changed during build; refusing mixed artifact"
                )
            os.replace(temporary, output)
        finally:
            temporary.unlink(missing_ok=True)
