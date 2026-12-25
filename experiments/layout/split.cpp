#include "geometry.hpp"
#include "replay_lru.hpp"
#include <cassert>
#include <omp.h>
#include <unordered_set>
struct Decode {U start,count;};
constexpr U splits=24;
int main(int argc,char** argv){
 Geometry g; Mapped<U> rank("rank.bin");
 assert(g.cols==24 && g.width==256 && g.rows==rank.count);
 std::string domain=argv[1],dir="tmp/"+domain+"/";U seed=std::stoul(argv[2]);
 Stream st(domain+"/test"); Mapped<Decode> dec(dir+"decode.index");Mapped<U> ids(dir+"decode.ids");
 assert(dec.count==st.index.count && ids.count%g.cols==0);
 Mapped<uint8_t> labels(domain+".labels");
 assert(labels.count==st.sessions.size() );
 U dataset=std::stoul(argv[3]);assert(dataset<=5 && (dataset<3)==(domain=="original"));
 bool off=(seed==0);
 dir="tmp/"+std::to_string(dataset)+"/";
 std::vector<U> indices;
 std::vector<L> work(1);
 for(auto s:st.order(seed)){
   if(labels.p[s]!=dataset)continue;
   auto [b,e]=st.sessions[s];
   for(U i=b;i<e;i++){
     indices.push_back(i);
     auto d=dec.p[i];
     assert(L(d.start+d.count)*g.cols<=ids.count);
     work.push_back(work.back()+st.index.p[i].size+L(d.count)*g.cols+d.count+1);
   }
 }
 #pragma omp parallel for num_threads(splits)
 for(U w=0;w<splits;w++){
   L start=std::lower_bound(work.begin(),work.end(),work.back()*w/splits)-work.begin();
   L end=std::lower_bound(work.begin(),work.end(),work.back()*(w+1)/splits)-work.begin();
   // Start with exactly the last 100k distinct nonfixed rows in recency order.
   Lru cache(rank,off?0:100000,off?0:100000);
   std::vector<U> prior;std::unordered_set<U> found;
   auto reverse_scan=[&](const U* p,L n){
     while(n && prior.size()<cache.capacity){
       U r=p[--n];if(rank.p[r]>=100000 && found.insert(r).second)prior.push_back(r);
     }
   };
   for(L j=start;j && prior.size()<cache.capacity;){
     U i=indices[--j];auto d=dec.p[i];auto seg=st.index.p[i];
     reverse_scan(ids.p+L(d.start)*g.cols,L(d.count)*g.cols);
     reverse_scan(st.ids.p+seg.offset,seg.size);
   }
   for(auto it=prior.rbegin();it!=prior.rend();++it)cache.touch(*it,0);
   L inputs=0,outputs=0,miss=0,at=0;
   std::string path=dir+std::to_string(seed)+"-"+std::to_string(w)+".miss";
   Mapped<U> out(path,work[end]-work[start]);
   auto step=[&](const U* p,L n,L avail,bool output=false){
     L pos=at++;
     if(off){std::copy(p,p+n,out.p+at);at+=n;}else for(L j=0;j<n;j++){
       if(j+64<avail)__builtin_prefetch(&cache.state[p[j+64]],1,1);
       U r=p[j],old=cache.state[r];if(old==absent)continue;
       if(!old)out.p[at++]=r;
       cache.touch(r,old);
     }
     cache.finish_segment();
     out.p[pos]=at-pos-1;miss+=out.p[pos];if(output)out.p[pos]|=1u<<31;
   };
   for(L j=start;j<end;j++){
     U i=indices[j];auto seg=st.index.p[i];inputs+=seg.tokens;
     step(st.ids.p+seg.offset,seg.size,seg.size);
     auto d=dec.p[i]; outputs+=d.count;
     for(L a=d.start;a<d.start+d.count;a++)step(ids.p+a*g.cols,g.cols,ids.count-a*g.cols,true);
   }
   assert(at==miss+outputs+end-start && at<=out.count);
   if(truncate(path.c_str(),at*sizeof(U)))throw std::runtime_error("truncate");
   #pragma omp critical
   {std::cout<<dataset<<" "<<seed<<" "<<w<<" "<<inputs<<" "<<outputs<<" "<<miss<<" "<<at<<std::endl;}
 }
}
