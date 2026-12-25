"""Two 2 KiB-aligned regions: grouped rows first, remaining rows in logical order."""
import hashlib
from pathlib import Path

import numpy as np


class CompactLayout:
    group_sectors = 1  # Native table directory ABI; compact dispatch handles variable spans.
    unit_sectors = 4
    row_start = 0

    def __init__(self, spec, seed):
        path = self.path = Path(spec.compact_groups_file)
        # Bind the physical image name to the exact index and geometry.
        with path.open("rb") as stream:
            self.digest = hashlib.file_digest(stream, "sha256").hexdigest()
            stream.seek(0)
            with np.load(stream, allow_pickle=False) as archive:
                namespace = spec.block if spec.hash_namespace is None else spec.hash_namespace
                legacy_block_mismatch = "hash_namespace" not in archive and archive["block"].item() != namespace
                self.frozen = "index_version" in archive
                if self.frozen and archive["index_version"].item() != 1:
                    raise ValueError("unsupported compact index version")
                self.reference_sizes = tuple(map(int, archive["sizes"]))
                if (legacy_block_mismatch or archive["seed"].item() != seed
                        or len(self.reference_sizes) != len(spec.sizes)
                        or any(a < 2 or a > b for a,b in zip(self.reference_sizes,spec.sizes))):
                    raise ValueError("compact groups belong to another hash namespace, seed or table")
                self.selected = [archive[f"keys_{order}"] for order in range(2, spec.n + 1)]
        self.sizes = spec.sizes
        self.row_bytes = 2 * spec.dim
        self.row_count = sum(self.sizes)
        self.groups = sum(map(len, self.selected))
        if not self.groups or self.row_count >= 2**31:
            raise ValueError("compact layout requires nonempty groups and int32 row IDs")
        self.rows_per_unit = (self.unit_sectors * 512) // self.row_bytes
        self.stride = self.unit_sectors * ((8 + self.rows_per_unit - 1) // self.rows_per_unit)
        self.front_sectors = self.groups * self.stride
        tail_rows = self.row_count - 8 * self.groups
        tail_units = (tail_rows + self.rows_per_unit - 1) // self.rows_per_unit
        self.sector_count = self.front_sectors + self.unit_sectors * tail_units
        self.bounds = np.r_[0, np.cumsum(self.sizes)]
        self.columns = []
        tail = group_start = 0
        for order, keys in enumerate(self.selected):
            if keys.ndim != 1 or keys.dtype != np.uint64:
                raise ValueError("invalid group hashes")
            sizes = self.reference_sizes[order*8:order*8+8]
            keys = keys[np.argsort(keys % np.uint64(sizes[0]))]
            for h,size in enumerate(sizes):
                rows = (keys % np.uint64(size)).astype(np.int32)
                perm = np.argsort(rows)
                ordered = rows[perm]
                if np.any(ordered[1:] == ordered[:-1]):
                    raise ValueError("group hashes overlap within a head")
                self.columns.append((ordered, perm.astype(np.int32), group_start, tail))
                tail += self.sizes[order*8+h] - len(keys)
            group_start += len(keys)

    def locate(self, ids):
        ids = np.asarray(ids, dtype=np.int64)
        if np.any(ids < 0) or np.any(ids >= self.row_count):
            raise ValueError("row outside compact table")
        sectors = np.empty_like(ids)
        offsets = np.empty_like(ids)
        heads = np.searchsorted(self.bounds[1:], ids, side="right")
        for col in np.unique(heads):
            mask = heads == col
            rows = ids[mask] - self.bounds[col]
            picked, perm, start, tail = self.columns[col]
            rank = np.searchsorted(picked, rows)
            tail_slot = rows - rank + tail
            lba = self.front_sectors + self.unit_sectors * (tail_slot // self.rows_per_unit)
            off = tail_slot % self.rows_per_unit * self.row_bytes
            if len(picked):
                hit = (rank < len(picked)) & (picked[np.minimum(rank, len(picked)-1)] == rows)
                lba[hit] = (start + perm[rank[hit]].astype(np.int64)) * self.stride
                unit, slot = divmod(col % 8, self.rows_per_unit)
                lba[hit] += unit * self.unit_sectors
                off[hit] = slot * self.row_bytes
            sectors[mask] = lba
            offsets[mask] = off
        return sectors, offsets

    def read_rows(self, image, ids):
        sector, offset = self.locate(ids)
        index = sector*256 + offset//2
        return np.ascontiguousarray(image.reshape(-1)[index[..., None] + np.arange(self.row_bytes//2)])

    def device_index(self, device):
        if self.frozen:
            from types import SimpleNamespace
            import torch
            tensors = {}
            # Load directly from the training artifact. Larger layers share the
            # base directory and carry only a small per-head geometry header.
            with np.load(self.path,allow_pickle=False) as archive:
                for name,dtype in (("meta",np.int32),("directory",np.int32),("low",np.uint8),("packed",np.uint32)):
                    values = archive[f"index_{name}"]
                    if values.dtype != dtype or (name == "meta" and values.shape != (len(self.reference_sizes),8)):
                        raise ValueError("invalid frozen compact index: "+name)
                    tensors[name] = torch.from_numpy(values).to(device)
            return SimpleNamespace(**tensors,primes=self.reference_sizes,rows=sum(self.reference_sizes),
                                   prefix=8*self.groups,
                                   compact_bytes=sum(t.numel()*t.element_size() for t in tensors.values()))
        from .compact_index import Index
        return Index(self.reference_sizes, self.selected, device)

    def device_meta(self, index):
        if self.sizes == self.reference_sizes:
            return index.meta
        # Membership and packed group IDs are identical. Only column starts and
        # tail bases depend on a particular layer's extra rows.
        import torch
        meta = index.meta.clone()
        meta[:,1] = torch.as_tensor(self.bounds[:-1], device=meta.device,dtype=meta.dtype)
        meta[:,7] = torch.tensor([8*self.groups+col[3] for col in self.columns],
                                 device=meta.device,dtype=meta.dtype)
        return meta
