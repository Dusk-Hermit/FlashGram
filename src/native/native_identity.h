#pragma once
#include <algorithm>
#include <cctype>
#include <string>
#include <sys/stat.h>
inline std::string engram_normalize_pci_bdf(std::string bdf) {
  std::transform(bdf.begin(),bdf.end(),bdf.begin(),[](unsigned char c){return std::tolower(c);});
  if(bdf.size()==16 && bdf.substr(0,4)=="0000")bdf=bdf.substr(4);
  return bdf;
}
// Compare the kernel character-device endpoint, including symlink aliases.
// Some libstdc++ versions reject filesystem::equivalent on special files.
inline bool engram_same_character_device(const char* a,const char* b) {
  struct stat left{},right{};
  return stat(a,&left)==0 && stat(b,&right)==0 && S_ISCHR(left.st_mode) &&
      S_ISCHR(right.st_mode) && left.st_rdev==right.st_rdev;
}
inline bool engram_same_directory(const char* a,const char* b) {
  struct stat left{},right{};
  return stat(a,&left)==0 && stat(b,&right)==0 && S_ISDIR(left.st_mode) &&
      S_ISDIR(right.st_mode) && left.st_dev==right.st_dev && left.st_ino==right.st_ino;
}
