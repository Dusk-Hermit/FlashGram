"""Checkpoint-derived conditional-memory geometry, not a serving adapter."""

import argparse
import hashlib
import math
import re
import struct
from dataclasses import asdict, dataclass
from pathlib import Path

from .assets import (
    SafeTensorBytes,
    checkpoint_mapping,
    contained,
    deepseek_tensor_keys,
    first_head_sizes,
    read_json,
)
from .lab_report import write_json


def positive(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def prime(n):
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    d, shifts = n - 1, 0
    while d % 2 == 0:
        d //= 2
        shifts += 1
    for base in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
        if base % n == 0:
            continue
        x = pow(base, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(shifts - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


@dataclass(frozen=True)
class ModelSpec:
    family: str
    module: int
    layer: int
    head_sizes: tuple[int, ...]
    head_dim: int
    padded_rows: int
    sharding: str
    hash_kind: str
    ngram_size: int
    heads_per_ngram: int

    @property
    def rows(self):
        return sum(self.head_sizes)

    def ownership(self, tp):
        positive(tp, "TP")
        if self.sharding == "whole_heads":
            per_rank = (len(self.head_sizes) + tp - 1) // tp
            return [
                (
                    sum(self.head_sizes[: r * per_rank]),
                    sum(self.head_sizes[: (r + 1) * per_rank]),
                )
                for r in range(tp)
            ]
        # Qwen's PLEVocabParallelEmbedding partitions the padded vocabulary.
        if self.padded_rows % tp:
            raise ValueError("padded vocabulary must be divisible by ETP")
        span = self.padded_rows // tp
        return [
            (min(r * span, self.rows), min((r + 1) * span, self.rows))
            for r in range(tp)
        ]

    def storage_edges(self, tp, disks):
        """Intersect actual rank row ownership with contiguous table placement."""
        positive(disks, "SSD count")
        spans, base = [], 0
        for head, size in enumerate(self.head_sizes):
            disk = min(disks - 1, head * disks // len(self.head_sizes))
            spans.append((base, base + size, disk))
            base += size
        return [
            {
                "rank": rank,
                "disks": sorted(
                    {disk for lo, hi, disk in spans if max(start, lo) < min(end, hi)}
                ),
            }
            for rank, (start, end) in enumerate(self.ownership(tp))
        ]


def describe(config, module=0):
    if type(module) is not int or module < 0:
        raise ValueError("invalid module index")
    text = config.get("text_config", config)
    if "engram_layer_ids" in text:
        sizes = first_head_sizes(text, layer_index=module)
        return ModelSpec(
            "deepseek_v4_1",
            module,
            text["engram_layer_ids"][module],
            sizes,
            256,
            text["engram_num_embeddings"][module],
            "whole_heads",
            "compressed_token_numpy_rng",
            text["engram_max_ngram_size"],
            text["engram_n_heads"],
        )
    if text.get("model_type") not in ("qwen4_exp_text", "qwen4_exp"):
        raise ValueError("unsupported conditional-memory architecture")
    layers = sorted(set(text.get("ple_layer_ids", [])))
    if module >= len(layers) or any(type(n) is not int or n < 1 for n in layers):
        raise ValueError("invalid one-based Qwen PLE layer configuration")
    ngram = positive(text.get("ngram_size"), "ngram_size")
    heads = positive(text.get("heads_per_ngram"), "heads_per_ngram")
    dim = positive(text.get("ple_embed_dim"), "ple_embed_dim")
    count = (ngram - 1) * heads
    if count < 1 or count > 4096 or dim % count:
        raise ValueError("invalid Qwen head geometry")
    candidate = positive(text.get("ngram_vocab_size_base"), "ngram_vocab_size_base")
    if candidate >= 2**32:
        raise ValueError("unsupported vocabulary bound")
    sizes = []
    while len(sizes) < (module + 1) * count:
        if prime(candidate):
            sizes.append(candidate)
        candidate += 1
    sizes = tuple(sizes[-count:])
    padding = positive(text.get("make_ngram_vocab_size_divisible_by", 128), "padding")
    rows = sum(sizes)
    return ModelSpec(
        "qwen3_8_flash_next",
        module,
        layers[module] - 1,
        sizes,
        dim // count,
        (rows + padding - 1) // padding * padding,
        "vocab_range",
        "raw_token_splitmix64_eos",
        ngram,
        heads,
    )


def tensor_info(reader, key):
    info = reader.header[key]
    widths = {
        "F8_E4M3": 1,
        "F8_E4M3FN": 1,
        "F8_E8M0": 1,
        "U8": 1,
        "BF16": 2,
        "F32": 4,
        "I64": 8,
    }
    if info.get("dtype") not in widths:
        raise ValueError(f"unsupported tensor dtype: {key}")
    lo, hi = info["data_offsets"]
    if hi - lo != math.prod(info["shape"]) * widths[info["dtype"]]:
        raise ValueError(f"tensor shape/byte size mismatch: {key}")
    return info, reader.base + lo


def checkpoint_parts(config, spec, mapping, weight_key=None):
    """Normalize monolithic and official shard_N row checkpoints, numerically."""
    if spec.family == "deepseek_v4_1":
        key = weight_key or f"model.layers.{spec.layer}.engram.embed.weight"
        key, scale = deepseek_tensor_keys(
            mapping, key, key.removesuffix("weight") + "scale"
        )
        return [(key, 0, spec.padded_rows)], scale
    candidates = [
        k
        for k in (mapping or {})
        if f".layers.{spec.layer}." in k
        and ".ngram_embedding." in k
        and k.endswith(".weight")
    ]
    if weight_key:
        match = re.fullmatch(r"(.+)\.shard_(\d+)\.weight", weight_key)
        candidates = (
            [k for k in candidates if k.startswith(match[1] + ".shard_")]
            if match
            else [weight_key]
        )
    if not candidates:
        raise ValueError("provide weight_key or an indexed Qwen PLE checkpoint")
    shards = [re.fullmatch(r"(.+)\.shard_(\d+)\.weight", key) for key in candidates]
    if any(shards):
        parts = config.get("text_config", config).get("split_ngram_parts", 512)
        positive(parts, "split_ngram_parts")
        if (
            not all(shards)
            or len({m[1] for m in shards}) != 1
            or {int(m[2]) for m in shards} != set(range(parts))
        ):
            raise ValueError(
                "incomplete, mixed or noncontiguous Qwen checkpoint shards"
            )
        chunk = (spec.padded_rows + parts - 1) // parts
        source = [
            (
                m[0],
                int(m[2]) * chunk,
                max(0, min(chunk, spec.padded_rows - int(m[2]) * chunk)),
            )
            for m in sorted(shards, key=lambda m: int(m[2]))
        ]
        return source, shards[0][1] + ".weight_scale"
    if len(candidates) != 1:
        raise ValueError("ambiguous PLE weight selection")
    return [(candidates[0], 0, spec.padded_rows)], candidates[0].removesuffix(
        "weight"
    ) + "weight_scale"


def checkpoint_inventory(root):
    """Check every indexed shard/header before GPU startup, without reading payloads."""
    root = Path(root).resolve()
    index = root / "model.safetensors.index.json"
    mapping = read_json(index).get("weight_map") if index.exists() else None
    if index.exists() and (
        not isinstance(mapping, dict)
        or not mapping
        or any(
            not isinstance(key, str) or not key or not isinstance(name, str) or not name
            for key, name in mapping.items()
        )
    ):
        raise ValueError("checkpoint index requires a nonempty tensor/file mapping")
    files = {}
    for key, name in (mapping or {}).items():
        files.setdefault(name, set()).add(key)
    if mapping is None:
        files["model.safetensors"] = set()
    inventory, tensors = [], 0
    for name, expected in sorted(files.items()):
        with SafeTensorBytes(contained(root, name)) as reader:
            actual = set(reader.header) - {"__metadata__"}
            if not actual or not expected.issubset(actual):
                raise ValueError(f"checkpoint shard lacks indexed tensors: {name}")
            reader.unchanged()
            inventory.append(
                {
                    "file": name,
                    "file_identity": reader.identity,
                    "tensors": len(actual),
                    "indexed_tensors": len(expected),
                }
            )
            tensors += len(actual)
    return {
        "scope": "all_shard_headers_and_bounds_not_payload_hash_or_model_validation",
        "index_sha256": hashlib.sha256(index.read_bytes()).hexdigest()
        if index.exists()
        else None,
        "file_count": len(inventory),
        "tensor_count": tensors,
        "total_file_bytes": sum(item["file_identity"][2] for item in inventory),
        "files": inventory,
    }


def inspect_checkpoint(
    root, *, module=0, weight_key=None, scale_key=None, tp=1, disks=1
):
    """Read only headers and a global scalar, never allocate table tensors."""
    root = Path(root).resolve()
    config_path = root / "config.json"
    config = read_json(config_path)
    spec = describe(config, module)
    mapping = checkpoint_mapping(root)
    parts, inferred_scale = checkpoint_parts(config, spec, mapping, weight_key)
    scale_key = scale_key or inferred_scale
    weight_key = parts[0][0]
    if spec.family == "deepseek_v4_1":
        weight_key, scale_key = deepseek_tensor_keys(mapping, weight_key, scale_key)

    def file_for(key):
        if mapping is not None and key not in mapping:
            raise ValueError(f"tensor absent from checkpoint index: {key}")
        return contained(
            root, mapping[key] if mapping is not None else "model.safetensors"
        )

    dtype, normalized = None, []
    for key, start, count in parts:
        with SafeTensorBytes(file_for(key)) as reader:
            info, offset = tensor_info(reader, key)
            if info["shape"] != [count, spec.head_dim] or (
                dtype and dtype != info["dtype"]
            ):
                raise ValueError("checkpoint geometry/dtype differs from descriptor")
            dtype = info["dtype"]
            normalized.append(
                {
                    "key": key,
                    "file": str(file_for(key).relative_to(root)),
                    "row_start": start,
                    "rows": count,
                    "byte_offset": offset,
                    "file_identity": reader.identity,
                }
            )
            reader.unchanged()
    global_scale = None
    if spec.family == "deepseek_v4_1":
        if dtype not in ("F8_E4M3", "F8_E4M3FN"):
            raise ValueError("DeepSeek V2 requires original FP8 bytes")
        codec, row_bytes = "ds_fp8_block32_ue8m0", 264
        with SafeTensorBytes(file_for(scale_key)) as reader:
            info, _ = tensor_info(reader, scale_key)
            if info["shape"] != [spec.padded_rows, 8] or info["dtype"] not in (
                "U8",
                "F8_E8M0",
            ):
                raise ValueError("invalid DeepSeek row scales")
            reader.unchanged()
    elif dtype == "BF16":
        codec, row_bytes = "qwen_bf16", spec.head_dim * 2
    elif dtype in ("F8_E4M3", "F8_E4M3FN"):
        codec, row_bytes = "qwen_fp8_global", spec.head_dim
        with SafeTensorBytes(file_for(scale_key)) as reader:
            info, offset = tensor_info(reader, scale_key)
            if info["dtype"] not in ("BF16", "F32") or math.prod(info["shape"]) != 1:
                raise ValueError("Qwen requires one global BF16 or FP32 scale")
            # Official FP8 PLE stores a BF16 scalar; promotion to FP32 is exact.
            raw_scale = reader.read(2 if info["dtype"] == "BF16" else 4, offset)
            if info["dtype"] == "BF16":
                raw_scale = b"\x00\x00" + raw_scale
            global_scale = struct.unpack("<f", raw_scale)[0]
            if not math.isfinite(global_scale) or global_scale <= 0:
                raise ValueError("invalid global FP8 scale")
            reader.unchanged()
    else:
        raise ValueError(
            "unsupported PLE checkpoint format; no requantization fallback"
        )
    hash_buffers = {}
    if spec.family == "qwen3_8_flash_next":
        from .qwen_reference import multipliers

        offsets, offset = [], 0
        for size in spec.head_sizes:
            offsets.append(offset)
            offset += size
        expected = {
            "layer_multipliers": list(multipliers(config, module)),
            "ngram_heads_vocab_sizes": list(spec.head_sizes),
            "ngram_heads_offsets": offsets,
        }
        parent = weight_key.split(".ngram_embedding.")[0]
        for name, values in expected.items():
            key = parent + "." + name
            value, origin = values, "config_derived"
            if mapping is None or key in mapping:
                with SafeTensorBytes(file_for(key)) as reader:
                    if key in reader.header:
                        info, start = tensor_info(reader, key)
                        if info["dtype"] != "I64" or info["shape"] != [len(values)]:
                            raise ValueError("invalid Qwen hash-buffer geometry")
                        value = list(
                            struct.unpack(
                                f"<{len(values)}q", reader.read(len(values) * 8, start)
                            )
                        )
                        if name != "layer_multipliers" and value != values:
                            raise ValueError(
                                "checkpoint hash vocabulary differs from table geometry"
                            )
                        origin = "checkpoint"
                    reader.unchanged()
            hash_buffers[name] = {"values": value, "source": origin}
    return {
        "schema_version": 1,
        "kind": "checkpoint_header_inspection_not_serving_validation",
        "descriptor": asdict(spec),
        "codec": codec,
        "record_bytes": row_bytes,
        "global_scale": global_scale,
        "hash_buffers": hash_buffers,
        "weight_payload_digest": "not_computed_header_inspection_only",
        "weight_key": weight_key,
        "weight_parts": normalized,
        "scale_key": scale_key,
        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "rank_rows": spec.ownership(tp),
        "rank_controller_edges": spec.storage_edges(tp, disks),
        "ssd_serving_adapter": "existing_ds_v2"
        if spec.family == "deepseek_v4_1"
        else "generic_v3_components_and_qwen_hook_full_model_acceptance_pending",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--module", type=int, default=0)
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--disks", type=int, default=1)
    parser.add_argument("--weight-key")
    parser.add_argument("--scale-key")
    args = parser.parse_args()
    result = inspect_checkpoint(
        args.checkpoint,
        module=args.module,
        tp=args.tp,
        disks=args.disks,
        weight_key=args.weight_key,
        scale_key=args.scale_key,
    )
    write_json(args.output, result)


if __name__ == "__main__":
    main()
