"""Bounded, read-only checkpoint export and versioned hot-set assets.

Safetensors headers follow the official byte format. No pickle, model import,
tensor dequantization, raw-device writes or checkpoint-sized allocations.
"""

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import stat
import struct
from dataclasses import asdict, dataclass
from pathlib import Path

from .layout import RECORD_BYTES
from .storage import Manifest, create_table, load_manifest


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def read_json(path):
    return json.loads(Path(path).read_text(), object_pairs_hook=unique_object)


def contained(root, name):
    root = Path(root).resolve()
    path = root / name
    if Path(name).is_absolute() or root not in path.resolve().parents:
        raise ValueError("checkpoint path escapes its directory")
    return path


class SafeTensorBytes:
    """Read selected one-byte tensors; validate the complete byte-range layout."""

    def __init__(self, path):
        self.fd = os.open(
            path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
        )
        try:
            info = os.fstat(self.fd)
            if not stat.S_ISREG(info.st_mode):
                raise ValueError("checkpoint must be a regular file")
            prefix = os.pread(self.fd, 8, 0)
            if len(prefix) != 8:
                raise ValueError("truncated safetensors prefix")
            size = struct.unpack("<Q", prefix)[0]
            if not 2 <= size <= min(100_000_000, info.st_size - 8):
                raise ValueError("invalid safetensors header size")
            raw = os.pread(self.fd, size, 8)
            if len(raw) != size or not raw.startswith(b"{"):
                raise ValueError("invalid safetensors header")
            self.header = json.loads(raw, object_pairs_hook=unique_object)
            if not isinstance(self.header, dict):
                raise ValueError("invalid safetensors header object")
            self.base = 8 + size
            spans = []
            for name, item in self.header.items():
                if name == "__metadata__":
                    if not isinstance(item, dict) or any(
                        not isinstance(k, str) or not isinstance(v, str)
                        for k, v in item.items()
                    ):
                        raise ValueError("invalid safetensors metadata")
                    continue
                if not isinstance(item, dict):
                    raise ValueError("invalid tensor metadata")
                shape, span = item.get("shape"), item.get("data_offsets")
                if (
                    not isinstance(shape, list)
                    or any(type(n) is not int or n < 0 for n in shape)
                    or not isinstance(span, list)
                    or len(span) != 2
                    or any(type(n) is not int for n in span)
                    or not 0 <= span[0] <= span[1] <= info.st_size - self.base
                ):
                    raise ValueError("invalid tensor bounds")
                if span[0] != span[1]:
                    spans.append(tuple(span))
            cursor = 0
            for begin, end in sorted(spans):
                if begin != cursor:
                    raise ValueError("safetensors overlap or hole")
                cursor = end
            if cursor != info.st_size - self.base:
                raise ValueError("unindexed safetensors data")
            self.identity = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)
        except BaseException:
            os.close(self.fd)
            raise

    def tensor(self, name, width, dtypes):
        item = self.header[name]
        shape = item["shape"]
        if (
            item.get("dtype") not in dtypes
            or len(shape) != 2
            or shape[1] != width
            or item["data_offsets"][1] - item["data_offsets"][0] != math.prod(shape)
        ):
            raise ValueError(f"{name}: expected one-byte [{width}] row format")
        return shape[0], self.base + item["data_offsets"][0]

    def read(self, size, offset):
        data = os.pread(self.fd, size, offset)
        if len(data) != size:
            raise ValueError("checkpoint short read")
        return data

    def unchanged(self):
        info = os.fstat(self.fd)
        if self.identity != (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns):
            raise ValueError("checkpoint changed during export")

    def close(self):
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


@dataclass(frozen=True)
class HeadShard:
    head_sizes: tuple[int, ...]
    tp_size: int
    rank: int

    def __post_init__(self):
        if (
            not self.head_sizes
            or any(type(n) is not int or n <= 0 for n in self.head_sizes)
            or type(self.tp_size) is not int
            or self.tp_size < 1
            or type(self.rank) is not int
            or not 0 <= self.rank < self.tp_size
        ):
            raise ValueError("invalid head shard")

    @property
    def local_heads(self):
        return (len(self.head_sizes) + self.tp_size - 1) // self.tp_size

    @property
    def head_start(self):
        return self.rank * self.local_heads

    @property
    def row_start(self):
        return sum(self.head_sizes[: self.head_start])

    @property
    def row_count(self):
        return sum(
            self.head_sizes[self.head_start : self.head_start + self.local_heads]
        )


def first_head_sizes(config, *, layer_index=0):
    """Same deterministic prime layout as the pinned first Engram (no RNG)."""
    config = config.get("text_config", config)
    if (
        config.get("engram_layer_ids", [None])[0] != 1
        or config.get("engram_head_dim") != 256
    ):
        raise ValueError("expected first Engram layer 1 with 256-wide heads")
    vocab, heads, maximum = (
        config.get(name)
        for name in ("engram_vocab_size", "engram_n_heads", "engram_max_ngram_size")
    )
    if (
        any(type(value) is not int for value in (vocab, heads, maximum))
        or not 2 <= vocab < 2**32 - 100_000
        or not 1 <= heads * (maximum - 1) <= 4096
        or maximum < 2
    ):
        raise ValueError("invalid Engram prime layout configuration")

    def prime(value):
        if value < 2:
            return False
        for divisor in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
            if value % divisor == 0:
                return value == divisor
        d, shifts = value - 1, 0
        while d % 2 == 0:
            d //= 2
            shifts += 1
        for base in (2, 7, 61):
            x = pow(base, d, value)
            if x in (1, value - 1):
                continue
            for _ in range(shifts - 1):
                x = x * x % value
                if x == value - 1:
                    break
            else:
                return False
        return True

    if type(layer_index) is not int or not 0 <= layer_index < len(
        config["engram_layer_ids"]
    ):
        raise ValueError("invalid Engram layer index")
    columns = heads * (maximum - 1)
    result, candidate = [], vocab
    while len(result) < columns * (layer_index + 1):
        if candidate >= 2**32:
            raise ValueError("prime layout exceeds upstream 32-bit primality contract")
        if prime(candidate):
            result.append(candidate)
        candidate += 1
    result = result[-columns:]
    if sum(result) > config["engram_num_embeddings"][layer_index]:
        raise ValueError("head ranges exceed checkpoint table")
    return tuple(result)


def deepseek_tensor_keys(mapping, weight_key, scale_key):
    """Resolve checkpoint `layers.*` vs loader `model.layers.*`, as a pair."""
    match = re.fullmatch(
        r"(?:model\.)?layers\.(\d+)\.engram\.embed\.weight", weight_key
    )
    if match is None:
        if not mapping or weight_key in mapping and scale_key in mapping:
            return weight_key, scale_key
        raise ValueError(f"tensor absent from checkpoint index: {weight_key}")
    layer = match[1]
    if not re.fullmatch(
        rf"(?:model\.)?layers\.{layer}\.engram\.embed\.scale", scale_key
    ):
        raise ValueError("DeepSeek payload and scale must name the same module")
    if not mapping or weight_key in mapping and scale_key in mapping:
        return weight_key, scale_key
    pairs = [
        (
            f"{prefix}layers.{layer}.engram.embed.weight",
            f"{prefix}layers.{layer}.engram.embed.scale",
        )
        for prefix in ("", "model.")
    ]
    pairs = [pair for pair in pairs if all(key in mapping for key in pair)]
    if len(pairs) != 1:
        available = [
            k for k in mapping if ".engram.embed." in k and f"layers.{layer}." in k
        ]
        raise ValueError(
            f"missing or ambiguous DeepSeek weight/scale pair for layer {layer}: {available[:8]}"
        )
    return pairs[0]


def checkpoint_mapping(root):
    root = Path(root)
    index = root / "model.safetensors.index.json"
    if index.exists():
        return read_json(index)["weight_map"]
    with SafeTensorBytes(root / "model.safetensors") as source:
        result = dict.fromkeys(
            (k for k in source.header if k != "__metadata__"), "model.safetensors"
        )
        source.unchanged()
        return result


def prepare_deployment(
    checkpoint,
    output,
    *,
    checkpoint_id,
    tokenizer_id,
    hash_id,
    tp_size=8,
    hot_indices=(),
    dynamic_payload_bytes=2_000_000_000,
    max_tokens=4096,
    cache_policy="set_lru",
    cache_ways=32,
    weight_key="model.layers.1.engram.embed.weight",
    scale_key="model.layers.1.engram.embed.scale",
    plan_only=False,
):
    from .policies import describe_policy

    checkpoint, output = Path(checkpoint).resolve(), Path(output).resolve()
    config = read_json(checkpoint / "config.json")
    sizes = first_head_sizes(config)
    HeadShard(sizes, tp_size, 0)
    describe_policy(cache_policy, 1, cache_ways)
    shards = [HeadShard(sizes, tp_size, rank) for rank in range(tp_size)]
    if (
        type(dynamic_payload_bytes) is not int
        or dynamic_payload_bytes <= 0
        or type(max_tokens) is not int
        or max_tokens < 1
    ):
        raise ValueError("invalid deployment budget")
    cache_sets = dynamic_payload_bytes // (tp_size * 256 * cache_ways)
    info = describe_policy(cache_policy, cache_sets, cache_ways)
    hot_indices = tuple(hot_indices)
    if (
        any(type(row) is not int or not 0 <= row < sum(sizes) for row in hot_indices)
        or len(set(hot_indices)) != len(hot_indices)
        or len(hot_indices) * 256 > 8_000_000_000
    ):
        raise ValueError(
            "invalid/duplicate hot indices or global 8GB payload budget exceeded"
        )
    report = {
        "schema_version": 1,
        "enabled": True,
        "layer_id": 1,
        "model_id": str(checkpoint),
        "checkpoint_id": checkpoint_id,
        "tokenizer_id": tokenizer_id,
        "hash_id": hash_id,
        "tp_size": tp_size,
        "head_sizes": sizes,
        "transport": "relay_host",
        "planner": "gpu",
        "cache_policy": cache_policy,
        "cache_ways": cache_ways,
        "max_tokens": max_tokens,
        "io_slots": 2,
        "verify_table_checksum": True,
        "verify_checkpoint_table": True,
        "global_dynamic_payload_bytes_actual": cache_sets * cache_ways * 256 * tp_size,
        "global_hot_payload_bytes_actual": len(hot_indices) * 256,
        "dynamic_resident_and_metadata_bytes": tp_size
        * (info["resident_bytes"] + info["ghost_and_control_bytes"]),
        "ranks": [
            {
                "table": f"rank-{rank}/table",
                "hotset": f"rank-{rank}/hot",
                "cache_sets": cache_sets,
                "row_start": shard.row_start,
                "row_count": shard.row_count,
            }
            for rank, shard in enumerate(shards)
        ],
    }
    from .layout import PackedLayout

    required = (
        sum(PackedLayout(shard.row_count).disk_bytes for shard in shards)
        + len(hot_indices) * 272
    )
    report["asset_bytes"] = required
    if plan_only:
        return report
    if output.exists() or not output.parent.is_dir():
        raise ValueError(
            "deployment output must be a new directory under an existing parent"
        )
    if shutil.disk_usage(output.parent).free < required + 16 * 1024**2:
        raise ValueError("insufficient disk space for all deployment assets")
    output.mkdir()
    for rank, shard in enumerate(shards):
        directory = output / f"rank-{rank}"
        directory.mkdir()
        manifest = Manifest(
            shard.row_count, checkpoint_id, tokenizer_id, hash_id, shard.row_start
        )
        export_checkpoint(
            checkpoint,
            directory / "table",
            manifest,
            weight_key=weight_key,
            scale_key=scale_key,
        )
        create_hotset(
            directory / "table",
            directory / "hot",
            [
                row
                for row in hot_indices
                if shard.row_start <= row < shard.row_start + shard.row_count
            ],
        )
    with (output / "adapter.json").open("x") as target:
        json.dump(report, target, indent=2)
    return report


def export_checkpoint(
    checkpoint, output, manifest, *, weight_key, scale_key, raw_u8=False
):
    """Export an explicit layer-1 range from HF single/sharded safetensors."""
    root = Path(checkpoint)
    for key in (weight_key, scale_key):
        if not re.search(r"(?:^|\.)layers\.1\.engram\.", key):
            raise ValueError(
                "only explicitly named first Engram layer tensors may be exported"
            )
    mapping = checkpoint_mapping(root)
    for key in (weight_key, scale_key):
        if key in mapping:
            contained(root, mapping[key])
    weight_key, scale_key = deepseek_tensor_keys(mapping, weight_key, scale_key)
    weight_file = contained(root, mapping.get(weight_key, "model.safetensors"))
    scale_file = contained(root, mapping.get(scale_key, "model.safetensors"))
    with SafeTensorBytes(weight_file) as weight, SafeTensorBytes(scale_file) as scale:
        rows, weight_base = weight.tensor(
            weight_key, 256, {"F8_E4M3", "F8_E4M3FN"} | ({"U8"} if raw_u8 else set())
        )
        scale_rows, scale_base = scale.tensor(scale_key, 8, {"F8_E8M0", "U8"})
        if rows != scale_rows or manifest.row_start + manifest.row_count > rows:
            raise ValueError("weight/scale rows or shard range mismatch")

        payload_digest, scale_digest = hashlib.sha256(), hashlib.sha256()

        def records():
            end = manifest.row_start + manifest.row_count
            for start in range(manifest.row_start, end, 4096):
                count = min(4096, end - start)
                payload = weight.read(count * 256, weight_base + start * 256)
                scales = scale.read(count * 8, scale_base + start * 8)
                payload_digest.update(payload)
                scale_digest.update(scales)
                for i in range(count):
                    yield payload[i * 256 : (i + 1) * 256] + scales[i * 8 : (i + 1) * 8]
            weight.unchanged()
            scale.unchanged()

        result = create_table(output, records(), manifest)
        with (Path(output) / "source.json").open("x") as target:
            json.dump(
                {
                    "schema_version": 1,
                    "row_start": manifest.row_start,
                    "row_count": manifest.row_count,
                    "table_sha256": result.data_sha256,
                    "weight_key": weight_key,
                    "scale_key": scale_key,
                    "payload_sha256": payload_digest.hexdigest(),
                    "scale_sha256": scale_digest.hexdigest(),
                },
                target,
                indent=2,
            )
        return result


def create_hotset(table, output, rows):
    """Explicit pretrained indices, never inferred from evaluation traces."""
    manifest = load_manifest(Path(table))
    ids = tuple(rows)
    if any(type(row) is not int for row in ids) or len(set(ids)) != len(ids):
        raise ValueError("hot indices must be unique integers")
    ids = tuple(sorted(ids))
    for row in ids:
        manifest.layout.address(row)
    output = Path(output)
    output.mkdir(exist_ok=False)
    digest = hashlib.sha256()
    table_digest = hashlib.sha256()
    with (
        (Path(table) / "table.bin").open("rb") as source,
        (output / "hot.bin").open("xb") as target,
    ):
        index, base = 0, 0
        while chunk := source.read(1024 * 1024):
            table_digest.update(chunk)
            while index < len(ids):
                row = ids[index]
                address = manifest.layout.address(row)
                offset = address.block * 1024 + address.offset
                if offset >= base + len(chunk):
                    break
                record = chunk[offset - base : offset - base + RECORD_BYTES]
                if len(record) != RECORD_BYTES:
                    raise ValueError("hot export short read")
                packed = struct.pack("<q", row) + record
                target.write(packed)
                digest.update(packed)
                index += 1
            base += len(chunk)
        if index != len(ids) or table_digest.hexdigest() != manifest.data_sha256:
            raise ValueError("table checksum mismatch during hot-set export")
        target.flush()
        os.fsync(target.fileno())
    meta = {
        "schema_version": 1,
        "table": asdict(manifest),
        "count": len(ids),
        "sha256": digest.hexdigest(),
    }
    with (output / "hot.json").open("x") as target:
        json.dump(meta, target, indent=2)
    return meta


def load_hotset(directory, manifest):
    directory = Path(directory)
    meta = read_json(directory / "hot.json")
    if meta.get("schema_version") != 1 or meta.get("table") != asdict(manifest):
        raise ValueError("hot-set identity does not match table")
    count = meta.get("count")
    if type(count) is not int or not 0 <= count <= manifest.row_count:
        raise ValueError("invalid hot-set count")
    path = directory / "hot.bin"
    if path.stat().st_size != count * (8 + RECORD_BYTES):
        raise ValueError("hot-set size mismatch")
    result, digest, previous = {}, hashlib.sha256(), -1
    with path.open("rb") as source:
        for _ in range(count):
            packed = source.read(8 + RECORD_BYTES)
            if len(packed) != 8 + RECORD_BYTES:
                raise ValueError("hot-set short read")
            row = struct.unpack_from("<q", packed)[0]
            manifest.layout.address(row)
            if row <= previous:
                raise ValueError("hot-set indices not sorted unique")
            previous = row
            digest.update(packed)
            result[row] = packed[8:]
    if digest.hexdigest() != meta.get("sha256"):
        raise ValueError("hot-set checksum mismatch")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    export = sub.add_parser("export")
    for key in (
        "checkpoint",
        "output",
        "weight-key",
        "scale-key",
        "checkpoint-id",
        "tokenizer-id",
        "hash-id",
    ):
        export.add_argument("--" + key, required=True)
    export.add_argument("--row-start", type=int, default=0)
    export.add_argument("--row-count", type=int, required=True)
    export.add_argument("--raw-u8", action="store_true")
    hot = sub.add_parser("hotset")
    hot.add_argument("--table", type=Path, required=True)
    hot.add_argument("--output", type=Path, required=True)
    hot.add_argument(
        "--indices",
        type=Path,
        required=True,
        help="JSON array of pretrained global row IDs",
    )
    deployment = sub.add_parser("deployment")
    for key in ("checkpoint", "output", "checkpoint-id", "tokenizer-id", "hash-id"):
        deployment.add_argument("--" + key, required=True)
    deployment.add_argument("--tp-size", type=int, default=8)
    deployment.add_argument("--max-tokens", type=int, default=4096)
    deployment.add_argument("--dynamic-payload-bytes", type=int, default=2_000_000_000)
    deployment.add_argument("--hot-indices", type=Path)
    deployment.add_argument("--cache-policy", default="set_lru")
    deployment.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    if args.command == "deployment":
        result = prepare_deployment(
            args.checkpoint,
            args.output,
            checkpoint_id=args.checkpoint_id,
            tokenizer_id=args.tokenizer_id,
            hash_id=args.hash_id,
            tp_size=args.tp_size,
            max_tokens=args.max_tokens,
            dynamic_payload_bytes=args.dynamic_payload_bytes,
            hot_indices=read_json(args.hot_indices) if args.hot_indices else (),
            cache_policy=args.cache_policy,
            plan_only=args.plan_only,
        )
        print(json.dumps(result, indent=2))
    elif args.command == "hotset":
        print(
            json.dumps(create_hotset(args.table, args.output, read_json(args.indices)))
        )
    else:
        manifest = Manifest(
            args.row_count,
            args.checkpoint_id,
            args.tokenizer_id,
            args.hash_id,
            args.row_start,
        )
        print(
            json.dumps(
                asdict(
                    export_checkpoint(
                        args.checkpoint,
                        args.output,
                        manifest,
                        weight_key=args.weight_key,
                        scale_key=args.scale_key,
                        raw_u8=args.raw_u8,
                    )
                )
            )
        )


if __name__ == "__main__":
    main()
