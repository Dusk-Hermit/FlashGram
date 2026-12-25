#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace fs = std::filesystem;
using U = uint32_t;
using L = uint64_t;
constexpr U absent = UINT32_MAX;

template<typename T> struct Mapped {
    T* p;
    size_t count;
    Mapped(fs::path file, size_t create=0) {
        int fd=open(file.c_str(), create ? O_RDWR|O_CREAT|O_TRUNC : O_RDONLY, 0644);
        if(fd<0) throw std::runtime_error("open "+file.string());
        if(create && ftruncate(fd,create*sizeof(T))) throw std::runtime_error("ftruncate");
        struct stat st{};
        if(fstat(fd,&st) || st.st_size%sizeof(T)) throw std::runtime_error("invalid file size");
        count=st.st_size/sizeof(T);
        p=(T*)mmap(nullptr,st.st_size,create ? PROT_READ|PROT_WRITE : PROT_READ,MAP_SHARED,fd,0);
        close(fd);
        if(p==MAP_FAILED) throw std::runtime_error("mmap "+file.string());
    }
    ~Mapped(){munmap(p,count*sizeof(T));}
};
struct Segment { L session,tokens,offset,size; };
struct Stream {
    Mapped<Segment> index;
    Mapped<U> ids;
    std::vector<L> bit_offset;
    std::vector<std::pair<size_t,size_t>> sessions;
    L bytes=0;
    Stream(std::string split):index(split+".index"),ids(split+".ids"){
        for(size_t i=0;i<index.count;++i){
            auto s=index.p[i];
            if(s.offset+s.size>ids.count) throw std::runtime_error("bad segment bounds");
            bit_offset.push_back(bytes);
            bytes+=(s.size+7)/8;
            if(i==0 || s.session!=index.p[i-1].session) sessions.emplace_back(i,i);
            sessions.back().second=i+1;
        }
    }
    std::vector<size_t> order(U seed) const {
        std::vector<size_t> v(sessions.size());
        std::iota(v.begin(),v.end(),0);
        std::shuffle(v.begin(),v.end(),std::mt19937(seed));
        return v;
    }
};

