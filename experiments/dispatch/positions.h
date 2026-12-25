#pragma once
#include <cstdint>
#include <random>
#include <algorithm>
#include <numeric>
// Random 4K pages with a 4K gap. One common list per trial, no adjacent merge.
inline void locations(uint64_t* a,int seed,int n,uint64_t first){
  int p[4096]; std::iota(p,p+4096,0);
  std::shuffle(p,p+4096,std::mt19937(seed));
  for(int i=0;i<n;i++)a[i]=first+uint64_t(p[i])*16;
}
