// At the row-pair/segment level, split actual co-visits by shared generating
// n-gram. Replay the exact original ranking, then remove these co-visits and
// allow every remaining partner to compete anew. Run from order-geometry/40b.
#include "../order/geometry.hpp"
#include <omp.h>
#include <cassert>
#include <iomanip>
#include <set>
#include <cmath>
#include <parallel/algorithm>
struct Occ { U row[8]; U seg, mask; };
struct Total {
    L visits=0, anchors=0, all_pairs=0, within=0, distinct_within_pairs=0;
    L orig[8]{}, only[8]{}, other[8]{};
    long double attrib=0, lower=0, upper=0, pair_slots=0;
    void merge(const Total &b){
        visits+=b.visits;anchors+=b.anchors;all_pairs+=b.all_pairs;
        within+=b.within;distinct_within_pairs+=b.distinct_within_pairs;
        attrib+=b.attrib;lower+=b.lower;upper+=b.upper;pair_slots+=b.pair_slots;
        for(U j=0;j<8;j++){orig[j]+=b.orig[j];only[j]+=b.only[j];other[j]+=b.other[j];}
    }
};
struct Data {
    Mapped<U> df,cls,po,post,inv,cum,rows;
    Mapped<L> ho,offset;
    Mapped<uint8_t> q;
    Data(std::string p):df(p+".df"),cls(p+".class"),po(p+".po"),post(p+".post"),
        inv(p+".inv"),cum(p+".cumulative"),rows(p+".rows"),ho(p+".ho"),
        offset(p+".offsets"),q(p+".quartile") {}
    U common(U x,U y)const{
        U c=cls.p[x],e=cls.p[y];assert(c!=absent && e!=absent);
        if(c==e)return df.p[x];
        const U *a=post.p+po.p[c], *ae=post.p+po.p[c+1], *b=post.p+po.p[e],*be=post.p+po.p[e+1];
        if(ae-a>be-b){std::swap(a,b);std::swap(ae,be);}
        U n=0;
        if(be-b>16*(ae-a)){
            for(;a<ae&&b<be;++a){b=std::lower_bound(b,be,*a);if(b<be&&*b==*a){++n;++b;}}
        }else while(a<ae&&b<be){
            if(*a==*b){++n;++a;++b;}else if(*a<*b)++a;else ++b;
        }
        return n;
    }
};
using V=std::vector<U>;
void addtop(const V &bins,U d,L out[8]){
    U idx=0;
    for(U k=d;k && idx<8;--k)
        for(U n=0;n<bins[k] && idx<8;++n)out[idx++]+=k;
}
int main(int argc,char **argv){
    if(argc!=3)return 2;
    std::ofstream curves(argv[2]);
    if(!curves)return 3;
    curves<<"mode,quartile,rank,visits,original,cross_only,within_only\n";
    Geometry g;
    assert(g.rows==115837464 && g.cols==16);
    std::string root=argv[1];
    Data all(root+"/0"),miss(root+"/1");
    Mapped<Segment> idx("../original.index");Mapped<U> tokens("../original.tokens");
    assert(idx.count==71230 && miss.offset.count==idx.count+1);
    // Unique tuple occurrences. Each segment uses the original cache-miss mask.
    std::vector<Occ> occ;occ.reserve(51000000);
    V tag(g.rows,absent),lookup(g.rows,absent),deg(g.rows+1);
    std::vector<L> keys;
    for(U i=0;i<idx.count;i++){
        for(L j=miss.offset.p[i];j<miss.offset.p[i+1];++j)tag[miss.rows.p[j]]=i;
        auto s=idx.p[i];const U *p=tokens.p+s.offset+3;
        keys.clear();
        for(int j=0;j<int(s.tokens);j++){
            L k=L(p[j])|(L(p[j-1])<<21);
            keys.push_back(k);keys.push_back((1ull<<63)|k|(L(p[j-2])<<42));
        }
        std::sort(keys.begin(),keys.end());
        keys.erase(std::unique(keys.begin(),keys.end()),keys.end());
        U seen=0, misses=0;
        constexpr L mask=(1ull<<21)-1;
        for(L k:keys){
            U col=(k>>63)*8;
            L h=(k&mask)*g.mult[0]^((k>>21)&mask)*g.mult[1];
            if(col)h^=((k>>42)&mask)*g.mult[2];
            Occ a{{},i,0};
            for(U j=0;j<8;++j){
                U r=a.row[j]=g.id(h,col+j);
                if(tag[r]==i)a.mask|=1u<<j;
                if(lookup[r]!=i){lookup[r]=i;seen++;misses+=tag[r]==i;}
                deg[r+1]++;
            }
            occ.push_back(a);
        }
        assert(seen==all.offset.p[i+1]-all.offset.p[i] && misses==miss.offset.p[i+1]-miss.offset.p[i]);
        for(L j=all.offset.p[i];j<all.offset.p[i+1];j++)assert(lookup[all.rows.p[j]]==i);
    }
    std::cerr<<occ.size()<<" unique gram-segment events\n";
    std::partial_sum(deg.begin(),deg.end(),deg.begin());
    assert(deg.back()==8*occ.size());
    V links(deg.back()),cur=deg;
    #pragma omp parallel for schedule(static)
    for(U i=0;i<occ.size();i++)
        for(U j=0;j<8;++j){U r=occ[i].row[j];links[__atomic_fetch_add(&cur[r],1u,__ATOMIC_RELAXED)]=8*i+j;}
    std::cout<<std::setprecision(17)<<"mode,quartile,rows,visits,all_pairs,within_events,within_pairs,attributed7,min7,max7,within_pair_slots_weighted";
    for(auto s:{"original","within_only","cross_only"})for(int j=1;j<=8;j++)std::cout<<","<<s<<j;
    std::cout<<"\n";
    for(int m=0;m<2;m++){
        Data &a=m?miss:all;
        Total totals[4];
        // At threshold k, there are n partners with count >= k. Add 1 at every
        // rank 1..n. A reverse cumulative sum recovers the exact rank curve.
        // Release the same rank grid used in report.cpp for Figure 7.
        const U active=std::count_if(a.df.p,a.df.p+a.df.count,[](U n){return n!=0;});
        std::set<U> grid;
        for(U i=1;i<=128;i++)grid.insert(i);
        for(double r=128;r<active;r*=1.035)grid.insert(U(r));
        for(U r:std::initializer_list<U>{256,512,1000,1024,4096,10000,16384,65536,100000,1000000,10000000,active})
            if(r<=active)grid.insert(r);
        std::vector<U> ranks(grid.begin(),grid.end());
        std::vector<uint16_t> bucket(active+1);
        assert(ranks.size()<65535);
        for(U i=1,j=0;i<=active;i++){
            if(j<ranks.size() && ranks[j]==i)++j;
            bucket[i]=j;
        }
        const size_t stride=ranks.size()+1;
        std::vector<L> end(4*3*stride);
        #pragma omp parallel
        {
            Total local[4];
            std::vector<L> partial(end.size());
            std::vector<L> pairs;
            V hist,other,only,ties;
            #pragma omp for schedule(dynamic,1024)
            for(U x=0;x<g.rows;x++){
                if(!a.df.p[x])continue;
                U d=a.df.p[x],cl=a.cls.p[x],v=a.inv.p[cl],q=a.q.p[x];
                assert(q<4 && a.ho.p[v+1]-a.ho.p[v]==d);
                auto &z=local[q];z.visits+=d;z.anchors++;
                auto *c=a.cum.p+a.ho.p[v];
                hist.assign(d+1,0);only.assign(d+1,0);
                U k=std::min(7u,c[0]);
                U cut=k?std::upper_bound(c,c+d,k,std::greater<U>())-c:0;
                U above=cut<d?c[cut]:0, tied=cut?c[cut-1]-above:0;
                U left=k-above;
                for(U i=1;i<=d;i++){hist[i]=c[i-1]-(i==d?0:c[i]);z.all_pairs+=c[i-1];}
                other=hist;ties.clear();pairs.clear();
                for(U j=deg[x];j<deg[x+1];j++){
                    U t=links[j],h=t%8;auto &o=occ[t/8];
                    if(m && !(o.mask>>h&1))continue;
                    U bits=(m?o.mask:255)&~(1u<<h);
                    while(bits){
                        U r=__builtin_ctz(bits);bits&=bits-1;
                        pairs.push_back((L(o.row[r])<<32)|o.seg);
                    }
                }
                // Even if two n-grams generated the same pair in one segment,
                // credit that pair only once.
                std::sort(pairs.begin(),pairs.end());
                pairs.erase(std::unique(pairs.begin(),pairs.end()),pairs.end());
                z.within+=pairs.size();
                for(size_t j=0;j<pairs.size();){
                    U y=pairs[j]>>32;size_t b=j++;
                    while(j<pairs.size() && pairs[j]>>32==y)j++;
                    U same=j-b,co=a.common(x,y);
                    assert(x!=y && same<=co && co<=d && other[co]);
                    --other[co];++other[co-same];++only[same];++z.distinct_within_pairs;
                    if(co>cut){z.attrib+=same;z.lower+=same;z.upper+=same;z.pair_slots+=d;}
                    else if(co==cut){
                        assert(tied);ties.push_back(same);
                        z.attrib+=(long double)same*left/tied;
                        z.pair_slots+=(long double)d*left/tied;
                    }
                }
                assert(ties.size()<=tied);
                std::sort(ties.begin(),ties.end());
                for(U j=0;j<std::min<U>(left,ties.size());++j)z.upper+=ties[ties.size()-j-1];
                for(U j=0;j+ (tied-left)<ties.size();++j)z.lower+=ties[j];
                U n0=0,n1=0,n2=0;
                L baseline=0,cross=0,internal=0;
                auto *bins=partial.data()+q*3*stride;
                for(U k=d;k>0;k--){
                    n0+=hist[k];n1+=other[k];n2+=only[k];
                    assert(n0==c[k-1] && n1<=n0 && n2<=n0 && n0<active);
                    baseline+=n0;cross+=n1;internal+=n2;
                    bins[bucket[n0]]++;
                    bins[stride+bucket[n1]]++;
                    bins[2*stride+bucket[n2]]++;
                }
                assert(cross+internal==baseline && internal==pairs.size());
                addtop(hist,d,z.orig);addtop(only,d,z.only);addtop(other,d,z.other);
            }
            #pragma omp critical
            {
                for(U i=0;i<4;i++)totals[i].merge(local[i]);
                for(size_t j=0;j<partial.size();++j)end[j]+=partial[j];
            }
        }
        for(U i=0;i<4;i++){
            auto &z=totals[i];
            Mapped<L> original(root+"/"+std::to_string(m)+".curve-"+std::to_string(i)+".u64");
            for(U j=0;j<8;j++)assert(z.orig[j]==original.p[j]);
            auto *bins=end.data()+3*i*stride;
            for(int k=0;k<3;k++){
                L *row=bins+stride*k;
                for(U r=ranks.size();r>0;r--)row[r-1]+=row[r];
                assert(row[0]==z.visits);
            }
            for(U j=0;j<ranks.size();j++){
                L o=bins[j+1],cr=bins[stride+j+1],wi=bins[2*stride+j+1];
                assert(o==original.p[ranks[j]-1] && cr<=o && wi<=o);
                if(j<8)assert(cr==z.other[j] && wi==z.only[j]);
                curves<<m<<","<<i+1<<","<<ranks[j]<<","<<z.visits<<","<<o<<","<<cr<<","<<wi<<"\n";
            }
            std::cout<<m<<","<<i+1<<","<<z.anchors<<","<<z.visits<<","<<z.all_pairs<<","<<z.within<<","<<z.distinct_within_pairs<<","<<z.attrib<<","<<z.lower<<","<<z.upper<<","<<z.pair_slots;
            for(auto p:{z.orig,z.only,z.other})for(int j=0;j<8;j++)std::cout<<","<<p[j];
            std::cout<<std::endl;
        }
        std::cerr<<"Validated ranks 1 to 8, mode "<<m<<"\n";
    }
}
