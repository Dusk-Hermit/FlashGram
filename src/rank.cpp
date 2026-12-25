// Exact count of signed XOR hashes. Partitioning is only for parallel sorting.
#include <algorithm>
#include <cstdint>
#include <vector>
#include <iostream>
#include <fstream>
#include <stdexcept>
#include <numeric>
using namespace std;
using L=int64_t; using U=uint64_t;
struct Pair{L key,count;};
struct Rank{
 vector<Pair> v; size_t pos=0,begin=0,end=0;
 L current(){return pos<v.size()?v[pos].count:0;}
 bool before(const Rank& o)const{
  return (2*(pos-begin)+1)*(o.end-o.begin)<(2*(o.pos-o.begin)+1)*(end-begin);
 }
};
int main(int argc,char**argv){
 ifstream plan(argv[1]);int n,threshold;L pad,eos,tokens;
 plan>>n>>pad>>eos>>tokens>>threshold;
 if(n!=3 && n!=4)throw runtime_error("order");
 vector<L> mult(n),size((n-1)*8);
 for(auto& x:mult)plan>>x;
 for(auto& x:size)plan>>x;
 if(!plan)throw runtime_error("invalid input");
 vector<Rank>a(n-1);
 for(int k=2;k<=n;k++){
  vector<vector<L>> bins(512);
  for(auto& b:bins)b.reserve(tokens/500+1024);
  L seen=0;
  for(int j=2;j<argc;j++){
   ifstream f(argv[j],ios::binary);
   uint32_t len;
   vector<uint32_t> ids;
   while(f.read((char*)&len,4)){
    if(!len||len>262144)throw runtime_error("invalid prompt");
    ids.resize(len);
    if(!f.read((char*)ids.data(),4*len))throw runtime_error("short prompt");
    seen+=len;
    for(int i=0;i<(int)len;i++){
     U key=0;bool crossed=false;
     for(int lag=0;lag<k;lag++){
      L tok=lag>i||crossed?pad:ids[i-lag];
      if(lag&&tok==eos)crossed=true;
      key^=U(tok)*U(mult[lag]);
     }
     bins[(key*11400714819323198485ull)>>55].push_back((L)key);
    }
   }
   if(!f.eof()||f.gcount())throw runtime_error("bad spool");
  }
  if(seen!=tokens)throw runtime_error("wrong token count");
  auto& out=a[k-2].v;
  #pragma omp parallel for schedule(dynamic)
  for(int i=0;i<512;i++){
   auto& b=bins[i];sort(b.begin(),b.end());
   vector<Pair> part;
   for(size_t l=0,r;l<b.size();l=r){
    r=l+1;while(r<b.size()&&b[l]==b[r])++r;
    if(L(r-l)>=threshold)part.push_back({b[l],L(r-l)});
   }
   vector<L>().swap(b);
   #pragma omp critical
   out.insert(out.end(),part.begin(),part.end());
  }
  sort(out.begin(),out.end(),[](Pair x,Pair y){return x.count!=y.count?x.count>y.count:x.key<y.key;});
  cerr<<"order "<<k<<" candidates "<<out.size()<<endl;
 }
 L rows=accumulate(size.begin(),size.end(),0LL),target=rows/160;
 vector<uint8_t> used(rows);
 vector<ofstream> files(n-1);
 for(int i=0;i<n-1;i++)files[i].open(to_string(i)+".keys",ios::binary);
 L f=0,total=0,examined=0;
 while(total<target){
  f=0;for(auto&o:a)f=max(f,o.current());if(!f)return 3;
  for(auto&o:a){
   o.end=o.begin=o.pos;
   while(o.end<o.v.size()&&o.v[o.end].count==f)++o.end;
  }
  while(total<target){
   int j=-1;
   for(int i=0;i<n-1;i++)if(a[i].pos<a[i].end&&(j<0||a[i].before(a[j])))j=i;
   if(j<0)break;
   auto&o=a[j];L key=o.v[o.pos++].key;examined++;
   L offsets[8],base=accumulate(size.begin(),size.begin()+8*j,0LL);
   bool keep=true;
   for(int h=0;h<8;h++){
    L p=size[8*j+h],r=key%p;
    offsets[h]=base+(r<0?r+p:r);base+=p;
    if(used[offsets[h]]){keep=false;break;}
   }
   if(!keep)continue;
   for(L id:offsets)used[id]=1;
   files[j].write((char*)&key,8);total++;
  }
 }
 for(auto& file:files)if(!file.flush())throw runtime_error("write");
 cout<<total<<" "<<examined<<" "<<f<<endl;
}
