"""Create local run directories and write JSON atomically."""

import json
import os
import secrets
from datetime import UTC, datetime
from pathlib import Path


def new_run(root: Path, command: str) -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    path = root / f"{stamp}-{command}-{secrets.token_hex(3)}"
    (path / "logs").mkdir(parents=True, exist_ok=False)
    return path


def write_json(path: Path, data):
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temporary.open("w") as output:
        json.dump(data, output, indent=2, ensure_ascii=False)
        output.write("\n")
    temporary.replace(path)
