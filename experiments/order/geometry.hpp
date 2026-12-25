#pragma once
#include "../stream.hpp"
struct Geometry {
    U rows,width,cols,heads=8,first_shift=1;
    std::vector<L> mult,prime,recip;
    std::vector<U> base;
    Geometry(){
        std::ifstream in("geometry.txt");in>>rows>>width>>cols;
        if(fs::exists("heads.txt")){
            std::ifstream head_file("heads.txt");
            if(!(head_file>>heads) || (heads!=1 && heads!=2))throw std::runtime_error("invalid single-head geometry");
        }
        if(fs::exists("first-shift.txt")){
            std::ifstream order_file("first-shift.txt");
            if(!(order_file>>first_shift) || first_shift<1 || first_shift>3)throw std::runtime_error("invalid first shift");
        }
        if(!cols || cols%heads || cols/heads+first_shift-1>3)throw std::runtime_error("invalid order count");
        mult.resize(cols/heads+first_shift);for(auto& m:mult)in>>m;
        U offset=0;
        for(U j=0;j<cols;++j){
            L p;in>>p;prime.push_back(p);recip.push_back(((__uint128_t)1<<64)/p);base.push_back(offset);offset+=p;
        }
        if(!in || offset!=rows)throw std::runtime_error("bad geometry");
    }
    U id(L hash,U j)const{
        L q=((__uint128_t)hash*recip[j])>>64;
        L rem=hash-q*prime[j];return base[j]+(rem>=prime[j]?rem-prime[j]:rem);
    }
};
inline L scramble(L x){x^=x>>30;x*=0xbf58476d1ce4e5b9ULL;x^=x>>27;x*=0x94d049bb133111ebULL;return x^(x>>31);}
size_t slots(size_t max){size_t s=8;while(s<max*2)s*=2;return s;}
struct Ngram {L hash;U col,count,position;};
struct Workspace {
    std::vector<U> lookup,rows,counts;
    std::vector<Ngram> grams;
    std::vector<uint8_t> boundaries;
    void encode(const Geometry& g,const U* padded,U n,bool track=false){
        boundaries.clear();
        grams.clear();rows.clear();counts.clear();
        lookup.assign(slots(size_t(n)*(g.cols/g.heads)),absent);
        for(U i=0;i<n;++i){
            auto t=padded+i+3;L h=t[0]*g.mult[0];
            for(U shift=1;shift<g.mult.size();++shift){
                h^=t[-int(shift)]*g.mult[shift];
                if(shift<g.first_shift)continue;
                U col=(shift-g.first_shift)*g.heads;
                size_t k=scramble(h+shift)&(lookup.size()-1);
                while(lookup[k]!=absent && (grams[lookup[k]].hash!=h || grams[lookup[k]].col!=col))k=(k+1)&(lookup.size()-1);
                if(lookup[k]==absent){lookup[k]=grams.size();grams.push_back({h,col,1,i});}
                else ++grams[lookup[k]].count;
            }
        }
        lookup.assign(slots(grams.size()*g.heads),absent);
        U previous_position=absent;
        for(auto item:grams){
          bool first=true;
          for(U j=item.col;j<item.col+g.heads;++j){
            U row=g.id(item.hash,j);size_t k=scramble(row)&(lookup.size()-1);
            while(lookup[k]!=absent && rows[lookup[k]]!=row)k=(k+1)&(lookup.size()-1);
            if(lookup[k]==absent){lookup[k]=rows.size();rows.push_back(row);counts.push_back(item.count);
                if(track){boundaries.push_back(g.heads==1 ? previous_position!=item.position : first);
                    previous_position=item.position;first=false;}}
            else counts[lookup[k]]+=item.count;
          }
        }
    }
};
