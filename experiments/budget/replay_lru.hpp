#pragma once
#include "stream.hpp"
// A timestamp log represents the exact LRU stack. Within a segment the IDs
// are distinct: updating their timestamps cannot affect other membership reads
// before the end-of-segment eviction. A fixed row uses a reserved timestamp.
struct Lru {
    std::vector<U> state,log;
    U capacity,size=0,head=0;
    Lru(const Mapped<U>& rank,U fixed,U cap):state(rank.count),capacity(cap) {
        for(size_t i=0;i<rank.count;++i) if(rank.p[i]<fixed) state[i]=absent;
        log.reserve(3*capacity+65536);
    }
    void touch(U row,U old){
        if(!old) ++size;
        log.push_back(row);
        state[row]=log.size();
    }
    void finish_segment(){
        while(size>capacity){
            U row=log[head++];
            if(state[row]==head){state[row]=0; --size;}
        }
        if(log.size()<=3u*capacity+65536) return;
        U kept=0;
        for(size_t j=head;j<log.size();++j){
            U row=log[j];
            if(state[row]==j+1){log[kept++]=row; state[row]=kept;}
        }
        if(kept!=size) throw std::runtime_error("bad LRU compaction");
        log.resize(kept); head=0;
    }
};
