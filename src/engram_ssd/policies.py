"""Deterministic partitioned policy oracles and explicit implementation registry.

Snapshot never updates policy state. Commit replays the supplied event sequence;
legacy pipeline supplies non-hot unique rows in first-reference order. Full-access
experiments may supply duplicates: do not silently deduplicate frequency events.
"""

from collections.abc import Iterable
from dataclasses import dataclass

from .cache import bucket_for
from .layout import validate_record

POLICIES = {"set_lru": 0, "set_fifo": 1, "set_clock": 2, "set_slru": 3, "set_s3fifo": 4}


@dataclass
class Entry:
    row: int
    record: bytes
    age: int
    frequency: int = 0
    segment: int = 0


class PartitionedPolicy:
    def __init__(self, sets=4, ways=32, policy="set_lru"):
        if (
            policy not in POLICIES
            or type(sets) is not int
            or sets < 1
            or type(ways) is not int
            or not 2 <= ways <= 256
        ):
            raise ValueError("unsupported partitioned policy configuration")
        self.sets, self.ways, self.policy = sets, ways, policy
        self.slots = [[None] * ways for _ in range(sets)]
        self.ghosts = [[] for _ in range(sets)]
        self.epochs, self.hands = [0] * sets, [0] * sets

    def snapshot(self, rows: Iterable[int]):
        result = {}
        for row in rows:
            for entry in self.slots[bucket_for(row, self.sets)]:
                if entry is not None and entry.row == row:
                    result[row] = entry.record
                    break
        return result

    def commit(self, ordered_rows):
        items = [(row, validate_record(data)) for row, data in ordered_rows]
        if any(type(row) is not int or not 0 <= row < 2**63 for row, _ in items):
            raise ValueError("invalid policy row")
        for row, record in items:
            self._access(row, record)

    def _access(self, row, record):
        index = bucket_for(row, self.sets)
        slots, ghosts = self.slots[index], self.ghosts[index]
        small = max(1, self.ways // 10)
        protected = max(1, self.ways * 4 // 5)

        def tick():
            self.epochs[index] += 1
            return self.epochs[index]

        def oldest(segment=None):
            return min(
                (
                    i
                    for i, e in enumerate(slots)
                    if e is not None and (segment is None or e.segment == segment)
                ),
                key=lambda i: (slots[i].age, i),
            )

        def count(segment):
            return sum(e is not None and e.segment == segment for e in slots)

        match = next(
            (i for i, e in enumerate(slots) if e is not None and e.row == row), None
        )
        if match is not None:
            entry = slots[match]
            entry.record = record
            if self.policy == "set_lru":
                entry.age = tick()
            elif self.policy == "set_clock":
                entry.frequency = 1
            elif self.policy == "set_slru":
                entry.segment, entry.age = 1, tick()
                if count(1) > protected:
                    demote = slots[oldest(1)]
                    demote.segment, demote.age = 0, tick()
            elif self.policy == "set_s3fifo":
                entry.frequency = min(3, entry.frequency + 1)
            return
        segment = 0
        if self.policy == "set_s3fifo" and row in ghosts:
            ghosts.remove(row)
            segment = 1
        empty = next((i for i, e in enumerate(slots) if e is None), None)
        if empty is None:
            if self.policy in ("set_lru", "set_fifo"):
                empty = oldest()
            elif self.policy == "set_clock":
                for _ in range(2 * self.ways + 1):
                    empty = self.hands[index]
                    self.hands[index] = (empty + 1) % self.ways
                    if not slots[empty].frequency:
                        break
                    slots[empty].frequency = 0
            elif self.policy == "set_slru":
                empty = oldest(0) if count(0) else oldest(1)
            else:
                # At most ways small promotions and 3*ways main reinsertions.
                for _ in range(6 * self.ways + 1):
                    if count(0) >= small or not count(1):
                        candidate = oldest(0)
                        entry = slots[candidate]
                        if entry.frequency > 1:
                            entry.segment, entry.frequency, entry.age = 1, 0, tick()
                            continue
                        if entry.row in ghosts:
                            ghosts.remove(entry.row)
                        ghosts.append(entry.row)
                        if len(ghosts) > self.ways - small:
                            ghosts.pop(0)
                    else:
                        candidate = oldest(1)
                        entry = slots[candidate]
                        if entry.frequency:
                            entry.frequency -= 1
                            entry.age = tick()
                            continue
                    empty = candidate
                    break
                if empty is None:
                    raise RuntimeError("S3-FIFO bounded progress invariant failed")
        slots[empty] = Entry(
            row, record, tick(), int(self.policy == "set_clock"), segment
        )


def describe_policy(policy, sets, ways):
    PartitionedPolicy(sets, ways, policy)
    resident = sets * ways
    # Resident values/tags/age/frequency/segment + ghost keys + per-set controls.
    return {
        "implementation": f"cuda-warp-partitioned-{policy}-v1",
        "algorithm": policy,
        "sets": sets,
        "ways": ways,
        "capacity_rows": resident,
        "resident_bytes": resident * (264 + 8 + 8 + 1 + 1),
        "ghost_and_control_bytes": sets * (ways * 8 + 8 + 4 + 4),
        "semantics": "snapshot_then_ordered_commit",
        "segments": "SLRU protected floor(0.8*ways); S3FIFO original-style warm fill, small floor(0.1*ways), compact FIFO ghost ways-small, frequency saturates at 3",
        "concurrency": "single_owner_one_warp_per_partition",
        "cuda_graph": "device_commit_supported_fixed_buffers",
        "source": "independent implementation; S3-FIFO design https://s3fifo.com/",
        "optimized_winner": False,
    }
