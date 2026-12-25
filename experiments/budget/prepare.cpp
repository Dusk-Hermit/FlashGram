#include "tables.hpp"
int main(int argc,char**argv){
 Geometry g;
 auto sel=train(g,argv[1],UINT32_MAX,false);
 std::cerr<<"selected "<<sel.size()<<std::endl;
 std::ofstream gr("../groups.bin",std::ios::binary);
 std::array<U,2> per{};
 std::vector<L> idx(1,0);
 for(auto &item:sel){
   per[item.order]++;
   idx.push_back(index_cost(g,idx.size(),per));
   auto a=group(g,item);
   gr.write((char*)a.data(),sizeof a);
 }
 std::cerr<<"index max "<<idx.back()<<" per order "<<per[0]<<' '<<per[1]<<std::endl;
 Mapped<U> rank("rank.bin");assert(rank.count==g.rows);
 std::vector<U> head(3200000,absent);
 for(U j=0;j<g.cols;j++)for(U r=g.base[j];r<g.base[j]+g.prime[j];r++)
     if(rank.p[r]<head.size()){assert(head[rank.p[r]]==absent);head[rank.p[r]]=j;}
 const L budget=128ULL<<20;
 for(U tp:{1,2,4,8}){
  std::array<U,8> pop{};
  std::vector<L> cost(1,0);
  for(U f=1;f<=head.size();f++){
    assert(head[f-1]<16);
    ++pop[head[f-1]/(16/tp)];
    if(f%(16*tp))continue;
    L bytes=L(f)*(160+8+160+26)+24*(f/16);
    for(U n:pop)if(n){U s=2;while(s<2*n)s*=2;bytes+=s*4;}
    cost.push_back(bytes);
  }
  for(U p=0;p<=100;p+=10){
   L c=budget*p/100;

   for(U modules:{2,4,8,16})for(U shared:{1,0}){
    U copies=tp*(shared?1:modules);
    U n=std::upper_bound(idx.begin(),idx.end(),(budget-c)/copies)-idx.begin()-1;
    U bins=std::upper_bound(cost.begin(),cost.end(),c/modules)-cost.begin()-1;
    L bytes=modules*cost[bins];
    assert(bytes<=c && copies*idx[n]<=budget-c);
    std::cout<<shared<<" "<<tp<<" "<<modules<<" "<<p<<" "<<n<<" "<<bins*16*tp<<" "<<copies*idx[n]<<" "<<bytes<<std::endl;
   }
  }
 }
}
