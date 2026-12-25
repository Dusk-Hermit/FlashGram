#pragma once
#include <cstddef>
#include <cstdint>

// Keep the pinned libnvm ABI intact. Its uint16_t max_entries cannot represent
// CAP.MQES+1 == 65536. Only that exact, independently decoded overflow may be
// repaired; saturating to 65535 is conservative for our 64-entry IO queues.
inline bool engram_controller_geometry(uint64_t cap, size_t page_size,
                                       uint16_t& legacy_entries) {
  if (!cap || cap == UINT64_MAX || page_size != 4096) return false;
  const uint32_t entries = uint32_t(cap & 0xffff) + 1u;
  const unsigned minimum = (cap >> 48) & 15u;
  const unsigned maximum = (cap >> 52) & 15u;
  if (minimum != 0 || maximum < minimum || entries < 64) return false;
  if (legacy_entries != uint16_t(entries)) return false;
  if (entries == 65536u) legacy_entries = UINT16_MAX;
  return true;
}
