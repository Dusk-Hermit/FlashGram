#pragma once
#include <cstddef>
#include <cstdint>

// Validate before indexing libnvm's variable-sized ioaddrs[] descriptor.
// Partial host GUP mappings must never become admin queues/Identify buffers.
inline bool engram_dma_covers(std::size_t page_size, std::size_t n_ioaddrs,
                              const std::uint64_t* addresses, std::size_t bytes) {
  constexpr std::size_t page = 4096;
  if (page_size != page || !bytes || bytes % page || !addresses ||
      n_ioaddrs < bytes / page) return false;
  for (std::size_t i = 0; i < bytes / page; ++i) {
    const auto address = addresses[i];
    if (!address || address % page || address > UINT64_MAX - (page - 1)) return false;
  }
  return true;
}

inline bool engram_dma_within_aperture(std::uint64_t first,std::uint64_t last,
                                       std::size_t page_size,std::size_t count,
                                       const std::uint64_t* addresses,std::size_t bytes) {
  if(!first || last<first || !engram_dma_covers(page_size,count,addresses,bytes))return false;
  for(std::size_t i=0;i<bytes/page_size;++i)
    if(addresses[i]<first || addresses[i]>last || last-addresses[i]<page_size-1)return false;
  return true;
}
// For already validated 4KiB-aligned full-page DMA mappings.
inline bool engram_dma_pages_disjoint(const std::uint64_t* a,std::size_t na,
                                      const std::uint64_t* b,std::size_t nb) {
  if(!a || !b || !na || !nb)return false;
  for(std::size_t i=0;i<na;++i)for(std::size_t j=0;j<nb;++j)if(a[i]==b[j])return false;
  return true;
}
