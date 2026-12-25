#include "geometry.hpp"
#include <omp.h>
#include <cassert>
constexpr int parts=24;
struct Run {
 std::string domain;
 U seed;
 L refs,miss;
 std::string path(int part)const{
   return "tmp/"+domain+"/"+std::to_string(seed)+"-"+std::to_string(part)+".miss";
 }
 Run(int k):domain(std::to_string(k/3)),seed(k%3==0?0:2510+k%3),refs(0),miss(0){
   std::ifstream in(domain+"-"+std::to_string(seed)+".counts");
   L inputs=0,outputs=0;
   std::array<bool,parts> seen{};
   for(int i=0;i<parts;i++){
     std::string d;U s,w;L a,b,m,len;
     in>>d>>s>>w>>a>>b>>m>>len;
     assert(in && d==domain && s==seed && w<parts && !seen[w] && fs::file_size(path(w))==len*sizeof(U));
     seen[w]=true;inputs+=a;outputs+=b;miss+=m;
   }
   std::array<L,6> expected{16683578,16667381,16673850,16667671,16676018,16666713};assert(inputs==expected.at(k/3) && outputs>0);
   refs=(inputs+outputs)*24;
 }
};
std::array<U,3> allocation(std::string pct,U rows){
    std::ifstream in("allocation.txt");
    U target,scanned,f,total,x,y,z;
    while(in>>target>>scanned>>f>>total>>x>>y>>z){
        if(target==std::stoul(pct)){
           assert(total==x+y+z && total==target);
           return {x,y,z};
        }
    }
    throw std::runtime_error("untrained target");
}
