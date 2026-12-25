#pragma once
#include <cuda_runtime.h>
#include <chrono>
#include <climits>
#include <stdexcept>
using Ticks=unsigned long long;
inline Ticks mono_ns(){return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();}
__device__ __forceinline__ Ticks device_ns(){
    Ticks t; asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t)::"memory");return t;
}
struct Exchange {alignas(64) unsigned req; alignas(64) unsigned ack; Ticks t;};
__global__ void clock_ping(Exchange* x){
    auto begin=device_ns();
    for(unsigned i=1;i<=48;++i){
        unsigned v;
        do{
            asm volatile("ld.acquire.sys.global.u32 %0,[%1];":"=r"(v):"l"(&x->req):"memory");
            if(device_ns()-begin>200000000ull)return;
        }while(v!=i);
        x->t=device_ns();
        asm volatile("st.release.sys.global.u32 [%0],%1;"::"l"(&x->ack),"r"(i):"memory");
    }
}
struct Bounds{long long lo=LLONG_MIN,hi=LLONG_MAX;};
struct Clock {
    Exchange *h=nullptr,*d=nullptr;
    Clock(){
        if(cudaHostAlloc(&h,sizeof(*h),cudaHostAllocMapped)!=cudaSuccess||cudaHostGetDevicePointer(&d,h,0)!=cudaSuccess)throw std::runtime_error("clock memory");
    }
    ~Clock(){cudaFreeHost(h);}
    Bounds measure(cudaStream_t s){
        *h={};
        Bounds best;
        clock_ping<<<1,1,0,s>>>(d);
        auto limit=mono_ns()+1000000000ull;
        for(unsigned i=1;i<=48;++i){
            auto before=mono_ns();
            __atomic_store_n(&h->req,i,__ATOMIC_RELEASE);
            while(__atomic_load_n(&h->ack,__ATOMIC_ACQUIRE)!=i)
                if(mono_ns()>limit)throw std::runtime_error("clock handshake timeout");
            auto after=mono_ns(),t=h->t;
            long long lo=(long long)before-(long long)t,hi=(long long)after-(long long)t;
            if(i==1||hi-lo<best.hi-best.lo)best={lo,hi};
        }
        if(cudaStreamSynchronize(s)!=cudaSuccess)throw std::runtime_error("clock exchange");
        return best;
    }
};
