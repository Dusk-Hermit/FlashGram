#include "steps.hpp"
int main(int argc,char** argv){
 Geometry g;std::string pct=argv[1];U ng=0;std::vector<U> slot(g.rows,absent),groups;
 auto chosen=allocation(pct,g.rows);
 for(U o=0;o<g.cols/8;o++){
   Mapped<L> keys("selected"+std::to_string(o));
   U take=chosen[o];assert(take<=keys.count);
   groups.push_back(take);
   for(U i=0;i<take;i++,ng++)for(U h=0;h<8;h++){auto& x=slot[g.id(keys.p[i],8*o+h)];if(x!=absent)throw std::runtime_error("row overlap");x=ng;}
 }
 U tail=0,per=2048/g.width;
 for(U& v:slot)if(v==absent)v=ng+tail++/per;
 assert(8ULL*ng+tail==g.rows);
 for(int k=0;k<18;k++){
   Run run(k);L reads=0,miss=0,genreads=0,genmiss=0,gen=0;
   #pragma omp parallel for reduction(+:reads,miss,genreads,genmiss,gen) num_threads(12)
   for(int w=0;w<parts;w++){
     Mapped<U> seq(run.path(w));
     std::vector<uint8_t> mark(ng+(tail+per-1)/per);std::vector<U> touched;
     for(L i=0;i<seq.count;){
       U tag=seq.p[i++]; bool output=tag>>31; L len=tag&0x7fffffff; if(output){gen++;genmiss+=len;}miss+=len;assert(i+len<=seq.count);
       for(L j=0;j<len;j++){
         if(j+48<len)__builtin_prefetch(&slot[seq.p[i+j+48]]);
         U a=slot[seq.p[i+j]];
         if(!mark[a]){mark[a]=1;touched.push_back(a);}
       }
       i+=len;
       if(output)genreads+=touched.size();reads+=touched.size();for(U a:touched)mark[a]=0;touched.clear();
     }
   }
   assert(miss==run.miss && reads<=miss);
   std::cout<<pct<<" "<<run.domain<<" "<<run.seed<<" "<<run.refs<<" "<<miss<<" "<<reads;
   for(U v:groups)std::cout<<" "<<v;
   std::cout<<" "<<gen*24<<" "<<genmiss<<" "<<genreads<<std::endl;
 }
}
