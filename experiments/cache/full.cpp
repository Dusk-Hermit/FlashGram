#include "geometry.hpp"
#include <omp.h>
#include <sstream>
#include <memory>
struct Decode { U offset,count; };
struct Turn { U row,position,dups; };
struct Link { U row,pos; };
struct Access { U prev,rank,mult,next; };
struct Trace {
   struct Chunk {
       std::vector<Link> shards[64];
       std::vector<std::pair<U,U>> repeated;
   };
   static const U chunks=64;
   std::unique_ptr<Access[]> seq;
   std::vector<Turn> turns;
   std::vector<std::pair<U,U>> repeated;
   U max_size=24,cols;
   Mapped<Decode> dec{"../decode.index"};
   Mapped<U> decode{"decode.ids"};
   Stream st{"original/test"};
   Mapped<U> mult{"original/test.mult"};
   void prepare(const Geometry& g,const Mapped<U>& rank,U seed){
      cols=g.cols;
      if (st.sessions.size()!=7909 || st.index.count!=71230 || mult.count!=st.ids.count || rank.count!=g.rows
           || dec.count!=71230 || decode.count!=26930553ULL*cols)throw std::runtime_error("bad cohort");
      U pos=1,rows=2048/g.width;
      for(auto s:st.order(seed)){
         auto [b,e]=st.sessions[s];
         for(U i=b;i<e;i++){
            auto t=st.index.p[i];
            turns.push_back({i,pos,0});
            pos+=t.size+dec.p[i].count*cols;
            max_size=std::max(max_size,U(t.size));
         }
      }
      if(pos!=1+st.ids.count+decode.count)throw std::runtime_error("length");
      seq.reset(new Access[pos]);
      std::vector<Chunk> part(chunks);
      L refs=0;
      #pragma omp parallel reduction(+:refs)
      {
         std::vector<U> seen((g.rows+rows-1)/rows,0);
         #pragma omp for schedule(dynamic)
         for(U c=0;c<chunks;c++){
            auto& a=part[c];
            U b=c*turns.size()/chunks,e=(c+1)*turns.size()/chunks;
            U n=(e<turns.size()?turns[e].position:pos)-turns[b].position;
            for(auto& v:a.shards)v.reserve(n/48);
            for(U j=b;j<e;j++){
               auto& t=turns[j];auto seg=st.index.p[t.row];U at=t.position;
               auto add=[&](U r,U m){
                  if(r>=g.rows)throw std::runtime_error("row");
                  seq[at].mult=m;
                  a.shards[r%64].push_back({r,at++});
               };
               for(L i=seg.offset;i<seg.offset+seg.size;i++){
                   U r=st.ids.p[i];
                   if(i+48<seg.offset+seg.size)__builtin_prefetch(&seen[st.ids.p[i+48]/rows],1,1);
                   auto& u=seen[r/rows];
                   if(u>=t.position)a.repeated.emplace_back(u-t.position,at-t.position);
                   else u=at;
                   add(r,mult.p[i]);refs+=mult.p[i];
               }
               t.dups=a.repeated.size();
               auto d=dec.p[t.row];
               if(d.offset+d.count>26930553)throw std::runtime_error("overflow");
               const U* v=decode.p+L(d.offset)*cols;
               for(U k=0;k<d.count;k++){
                  // One row per head. Require distinct units before the one-token fast path.
                  for(U h=0;h<cols;h++,v++){
                     if(h && v[-1]/rows>=*v/rows)throw std::runtime_error("duplicate decode unit");
                     add(*v,1);
                  }
               }
               if(at!=(j+1<turns.size()?turns[j+1].position:pos))throw std::runtime_error("gap");
            }
         }
      }
      if(refs!=50024809ULL*cols)throw std::runtime_error("bad multiplicities");
      for(U c=0;c<chunks;c++){
         for(U j=c*turns.size()/chunks;j<(c+1)*turns.size()/chunks;j++)turns[j].dups+=repeated.size();
         repeated.insert(repeated.end(),part[c].repeated.begin(),part[c].repeated.end());
      }
      std::cerr<<"encoded "<<omp_get_wtime()-start<<std::endl;
      #pragma omp parallel for schedule(dynamic,1)
      for(U sh=0;sh<64;sh++){
         std::vector<U> last((g.rows+63)/64,0);
         for(auto& a:part){
            auto& v=a.shards[sh];
            for(U j=0;j<v.size();j++){
               if(j+24<v.size()){
                   auto x=v[j+24];
                   __builtin_prefetch(&last[x.row/64],1,1);
                   __builtin_prefetch(&rank.p[x.row],0,1);
                   __builtin_prefetch(&seq[x.pos],1,1);
               }
               auto x=v[j];U& prev=last[x.row/64];
               seq[x.pos].prev=prev;seq[x.pos].rank=rank.p[x.row];seq[x.pos].next=absent;
               if(prev)seq[prev].next=x.pos;
               prev=x.pos;
            }
            std::vector<Link>().swap(v);
         }
      }
      std::cerr<<"linked "<<omp_get_wtime()-start<<std::endl;
   }
   double start=omp_get_wtime();
   std::string run(U cap,U pct,U seed) const{
      U dyn=cap*pct/100,fix=cap-dyn,left=1,count=0,dup=0;
      L fh=0,dh=0,miss=0,unique=0,merged=0;
      L fdec=0,ddec=0,missdec=0;
      std::vector<uint8_t> absent_row(max_size);
      const Access* s=seq.get();
      auto evict=[&](U e){
          while(count>dyn){
             const auto& x=s[left++];
             count-=x.rank>=fix && x.next>=e;
          }
          if(left>e)throw std::runtime_error("LRU underflow");
      };
      for(auto [i,b,d]:turns){
          U end=b+st.index.p[i].size;
          for(U j=b;j<end;j++){
             const auto& x=s[j];
             bool f=x.rank<fix,h=!f && x.prev>=left,a=!(f||h);
             fh+=f?x.mult:0;dh+=h?x.mult:0;miss+=a?x.mult:0;
             count+=a;unique+=a;absent_row[j-b]=a;
          }
          while(dup<d){
             auto [x,y]=repeated[dup++];
             merged+=absent_row[x]&absent_row[y];absent_row[x]|=absent_row[y];
          }
          evict(end);
          U lim=end+dec.p[i].count*cols;
          for(U first=end;first<lim;first+=cols){
             U f=0,h=0;
             for(U j=first;j<first+cols;j++){
                const auto& x=s[j];
                bool fixed=x.rank<fix;
                f+=fixed;h+=!fixed && x.prev>=left;
             }
             U a=cols-f-h;fdec+=f;ddec+=h;missdec+=a;count+=a;
             evict(first+cols);
          }
      }
      std::ostringstream out;
      out<<cap<<','<<pct<<','<<seed<<','<<fix<<','<<dyn<<','<<fh+dh+miss+fdec+ddec+missdec<<','<<fh+fdec<<','<<dh+ddec<<','<<miss+missdec<<','<<unique+missdec<<','<<unique+missdec-merged<<','<<fdec<<','<<ddec<<','<<missdec;
      return out.str();
   }
};
int main(int argc,char** argv){
   Geometry g;Mapped<U> rank("rank.bin");U seed=std::stoul(argv[1]);
   if(std::count_if(rank.p,rank.p+rank.count,[](U r){return r<3200000;})!=3200000)throw std::runtime_error("ranks");
   Trace tr;tr.prepare(g,rank,seed);
   std::vector<std::pair<U,U>> jobs;
   for(U c:{25000,50000,200000,100000,3200000,1600000,800000,400000})
     for(U p:{50,0,100,30,10,20,40,60,70,80,90,1,2,3,4,5,6,7,8,9,91,92,93,94,95,96,97,98,99})jobs.emplace_back(c,p);
   #pragma omp parallel for schedule(dynamic,1)
   for(size_t j=0;j<jobs.size();j++){
      auto [c,p]=jobs[j];auto line=tr.run(c,p,seed);
      #pragma omp critical
      {std::cout<<line<<std::endl;}
   }
   std::cerr<<"completed "<<omp_get_wtime()-tr.start<<std::endl;
}
