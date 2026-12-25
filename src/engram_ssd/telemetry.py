"""Bounded device-timeline export, explicitly outside the measured hot path."""

import fcntl
import json
import shutil
from pathlib import Path

from .analysis import analyze
from .html_report import write_html
from .lab_report import new_run, write_json


def export_profile(
    pipeline,
    root,
    *,
    metadata,
    warmup=0,
    associations=(),
    quota_bytes=1024**3,
    min_free_bytes=256 * 1024**2,
):
    root = Path(root)
    if not root.is_absolute():
        raise ValueError("absolute profile root required")
    if any(type(v) is not int or v < 0 for v in (quota_bytes, min_free_bytes)):
        raise ValueError("invalid profile disk budget")
    if len(json.dumps(metadata)) > 65536:
        raise ValueError("profile metadata exceeds 64 KiB")
    associations = tuple(associations)
    if (
        len(associations) > pipeline.profile_capacity
        or len(json.dumps(associations)) > pipeline.profile_capacity * 16384
    ):
        raise ValueError("request associations exceed bounded profile budget")
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".quota.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _export_profile(
            pipeline,
            root,
            metadata=metadata,
            warmup=warmup,
            associations=associations,
            quota_bytes=quota_bytes,
            min_free_bytes=min_free_bytes,
        )


def _export_profile(
    pipeline, root, *, metadata, warmup, quota_bytes, min_free_bytes, associations=()
):
    from .study import tree_bytes

    root = Path(root)
    if not root.is_absolute() or type(warmup) is not int or warmup < 0:
        raise ValueError("absolute profile root and nonnegative warmup required")
    root.mkdir(parents=True, exist_ok=True)
    reserve = (
        pipeline.profile_capacity * (24576 + len(json.dumps(metadata)))
        + len(json.dumps(associations))
        + 1024**2
    )
    if (
        tree_bytes(root) + reserve > quota_bytes
        or shutil.disk_usage(root).free < min_free_bytes + reserve
    ):
        raise ValueError(
            "profile quota/free-space limit; no automatic history deletion"
        )
    snapshot = pipeline.profile_snapshot()
    folder = new_run(root, "timeline")
    records = []
    for value in snapshot["records"]:
        records.append(
            dict(metadata)
            | value
            | {
                "schema_version": 1,
                "status": "pass"
                if value["counters"]["planning_error"] == 0
                else "fail",
                "warmup": value["batch"] < warmup
                or (
                    metadata.get("dispatch_correlation_enabled", False)
                    and value.get("dispatch_id") is None
                ),
            }
        )
    from .trace_join import join

    records, association_status = join(records, associations)
    if metadata.get("workload") == "five-method-matrix":
        from .matrix_profile import label_records
        records = label_records(records)
    with (folder / "timeline.jsonl").open("x") as output:
        for record in records:
            output.write(json.dumps(record, separators=(",", ":")) + "\n")
    write_json(
        folder / "snapshot.json",
        {
            "attempted": snapshot["attempted"],
            "dropped": snapshot["dropped"],
            "metadata": metadata,
            "associations": association_status,
        },
    )
    result = analyze(records)
    result.update(
        attempted=snapshot["attempted"],
        dropped=snapshot["dropped"],
        sampling="bounded GPU globaltimer; disabled baseline required",
        metadata=metadata,
        associations=association_status,
    )
    write_json(folder / "analysis.json", result)
    write_html(folder / "index.html", result, "Engram 分阶段 GPU 时间线")
    return folder
