#include "tables.hpp"
#include <omp.h>
#include <sstream>
#include <map>
struct Job{U tp,m,p,n,f;L ix,cc;};
int main(int argc,char**argv){
 Geometry g;Stream stream("original/test");
 Mapped<U> rank("rank.bin"),decode("decode.ids");
 Mapped<Turn> turns("../decode.index"); Mapped<RowSet> groups("../groups.bin");
 assert(g.rows==115837464 && g.width==160 && g.cols==16 && rank.count==g.rows);
 assert(stream.sessions.size()==7909 && stream.index.count==71230 && turns.count==stream.index.count && decode.count==26930553ULL*16);
 std::vector<Job> jobs; Job j{};
 std::ifstream in("../tasks");
 int node=std::stoi(argv[1]),i=0;
 while(in>>j.tp>>j.n>>j.f){
   if(i++%8==node)jobs.push_back(j);
 }
 assert(jobs.size()>=19);
 double t0=omp_get_wtime();
 #pragma omp parallel for schedule(dynamic,1)
 for(int task=0;task<int(jobs.size()*2);task++){
   U seed=2511+task%2;
   U tp=jobs[task/2].tp,n=jobs[task/2].n,f=jobs[task/2].f;
   std::vector<U> slot(g.rows,absent);
   std::array<U,2> per{};
   for(U i=0;i<n;i++){
    RowSet a=groups.p[i];
    per[a[0]>=g.base[8]]++;
    for(U r:a){assert(slot[r]==absent);slot[r]=i;}
   }
   L ix=index_cost(g,n,per);
   U rear=0;
   for(U h=0;h<16;h++){
     U tag=(h/(16/tp))<<28;
     for(U r=g.base[h];r<g.base[h]+g.prime[h];r++){
       U& v=slot[r];
       if(v==absent)v=n+rear++/12;
       v|=tag;
     }
   }
   assert(rear+8*n==g.rows);
   std::vector<uint8_t> mask(n+(rear+11)/12);
   std::vector<U> touched;
   Lru cache(rank,f,f);
   L refs=0,miss=0,reads=0,dec=0,merged=0,front=0;
   auto step=[&](const U* rows,U count){
     for(U k=0;k<count;k++){
       U r=rows[k],old=cache.state[r];
       if(old==absent)continue;
       if(old==0){
         ++miss;
         U info=slot[r],u=info&0x0fffffff,b=1U<<(info>>28);
         if(!mask[u])touched.push_back(u);
         if(!(mask[u]&b)){++reads;front+=u<n;}
         mask[u]|=b;
       }
       if(f)cache.touch(r,old);
     }
     if(f)cache.finish_segment();
     merged+=touched.size();
     for(U u:touched)mask[u]=0;
     touched.clear();
   };
   for(auto session:stream.order(seed)){
    auto [lo,hi]=stream.sessions[session];
    for(L i=lo;i<hi;i++){
      auto s=stream.index.p[i];auto d=turns.p[i];
      refs+=(s.tokens+d.len)*16;
      assert(d.start+L(d.len)<=26930553);
      auto issue=[&](const U* rows,U size,U width){
       for(U k=0;k<size;k+=width){
         U span=std::min(width,size-k);
         for(U v=0;v<span&&k+v+48<size;v++){
           U id=rows[k+v+48];
           __builtin_prefetch(cache.state.data()+id,1,1);
           __builtin_prefetch(slot.data()+id,0,1);
         }
         if(width==16)step(rows+k,span);
       }
      };
      const U* ids=stream.ids.p+s.offset;
      for(U k=0;k<s.size;k+=64){
        U e=std::min(L(k+64),s.size);
        for(U v=k+64;v<s.size&&v<k+128;v++){
          __builtin_prefetch(cache.state.data()+ids[v],1,1);
          __builtin_prefetch(slot.data()+ids[v],0,1);
        }
        for(U v=k;v<e;v++){
          U r=ids[v],old=cache.state[r];if(old==absent)continue;
          if(!old){
           ++miss;
           U info=slot[r],u=info&0x0fffffff,b=1U<<(info>>28);
           if(!mask[u])touched.push_back(u);
           if(!(mask[u]&b)){++reads;front+=u<n;}
           mask[u]|=b;
          }
          if(f)cache.touch(r,old);
        }
      }
      if(f)cache.finish_segment();
      merged+=touched.size();for(U u:touched)mask[u]=0;touched.clear();
      L before=reads;
      issue(decode.p+16ULL*d.start,d.len*16,16);
      dec+=reads-before;
    }
   }
   assert(refs==1231285792 && merged<=reads && reads<=miss);
   if(f==100000 && tp==1 && !n){assert(miss==(seed==2511?333522054:333405408));assert(reads==(seed==2511?333244388:333128300));}
   std::ostringstream s;
   s<<tp<<','<<seed<<','<<n<<','<<per[0]<<','<<per[1]<<','<<f*2<<','<<ix<<','<<refs<<','<<miss<<','<<reads<<','<<front<<','<<dec<<','<<merged;
   #pragma omp critical
   {std::cout<<s.str()<<std::endl;std::cerr<<task<<" "<<omp_get_wtime()-t0<<std::endl;}
 }
}
