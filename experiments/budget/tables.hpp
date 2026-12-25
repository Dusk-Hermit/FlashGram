#include "geometry.hpp"
#include "replay_lru.hpp"
#include <cassert>
#include <chrono>
#include <parallel/algorithm>
using Clock=std::chrono::steady_clock;
struct Type {L key; U count,reserved;};
struct Turn {U start,len;};
struct Group {U order; L hash;};
using RowSet=std::array<U,8>;
RowSet group(const Geometry& g,Group x){
    RowSet a;
    for(U i=0;i<8;i++)a[i]=g.id(x.hash,8*x.order+i);
    return a;
}
// One mixed ranking, break frequency ties by original key order. The quota
// alternative consumes the same sorted candidates and the same total budget.
std::vector<Group> train(const Geometry& g, const char* file,U target,bool quota){
    Mapped<Type> types(file);
    assert(types.count<UINT32_MAX);
    std::vector<L> order(types.count);
    L frequency=0;
    #pragma omp parallel for reduction(+:frequency)
    for(L i=0;i<types.count;i++){
        frequency+=types.p[i].count;
        order[i]=(L(UINT32_MAX-types.p[i].count)<<32)|i;
        if(i)assert(types.p[i-1].key<types.p[i].key);
    }
    assert(frequency==2ULL*560025656);
    __gnu_parallel::sort(order.begin(),order.end());
    std::vector<uint8_t> used(g.rows);
    U limits[2]={0,0},selected[2]={0,0};
    for(U j=0;j<16;j++)limits[j/8]+=g.prime[j];
    for(auto& x:limits)x/=160;
    if(quota)assert(target==limits[0]+limits[1]);
    std::vector<Group> groups;
    for(L entry:order){
        L key=types.p[U(entry)].key;
        U o=key>>63;
        if(quota && selected[o]>=limits[o])continue;
        constexpr L mask=(1ULL<<21)-1;
        L h=(key&mask)*g.mult[0]^((key>>21)&mask)*g.mult[1];
        if(o)h^=((key>>42)&mask)*g.mult[2];
        auto a=group(g,{o,h});
        bool ok=true;
        for(U r:a)if(used[r])ok=false;
        if(!ok)continue;
        for(U r:a)used[r]=1;
        groups.push_back({o,h});selected[o]++;
        if(groups.size()==target)return groups;
    }
    return groups;
}
L index_cost(const Geometry& g,U n,const std::array<U,2>& per){
    if(!n)return 0;
    L size=8ULL*n+32*g.cols;
    for(auto p:g.prime)size+=4*((p+255)/256+1);
    for(U k:per){
        U bits=k<2?1:32-__builtin_clz(k-1);
        size+=28*((L(k)*bits+31)/32+1);
    }
    return size;
}
