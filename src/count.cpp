// Exact external merge of sorted (signed hash, occurrence count) runs.
// All files are local little-endian x86_64 intermediates on the data volume.
#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <queue>
#include <stdexcept>
#include <string>
#include <vector>

struct Pair { int64_t key; uint64_t count; };
static_assert(sizeof(Pair) == 16);
struct Cursor { Pair value; size_t source; };
struct Greater {
    bool ranked;
    bool operator()(const Cursor& a, const Cursor& b) const {
        if (ranked && a.value.count != b.value.count) return a.value.count < b.value.count;
        return a.value.key > b.value.key;
    }
};
static bool read_pair(std::ifstream& f, Pair& x) {
    if (f.read(reinterpret_cast<char*>(&x), sizeof(x))) return true;
    if (!f.eof() || f.gcount()) throw std::runtime_error("short count record");
    return false;
}
template<class T>
static void put(std::ofstream& f, const T& x) {
    f.write(reinterpret_cast<const char*>(&x), sizeof(x));
}
static void run(int argc, char** argv) {
    if (argc < 4) throw std::runtime_error("mode output inputs");
    std::string mode=argv[1], out=argv[2];
    const bool select=mode=="select", ranked=select || mode=="rankmerge";
    if (!ranked && mode!="countmerge") throw std::runtime_error("unknown operation");
    std::array<int64_t,8> sizes{};
    std::array<std::vector<uint32_t>,8> histogram;
    std::array<std::vector<bool>,8> used;
    int first=3;
    uint64_t goal=0;
    if (select) {
        if (argc < 13) throw std::runtime_error("select needs goal, eight table sizes and runs");
        goal=std::stoull(argv[first++]);
        for (size_t h=0; h<sizes.size(); ++h) {
            sizes[h]=std::stoll(argv[first++]);
            histogram[h].resize(sizes[h]);
            used[h].resize(sizes[h]);
        }
    }
    std::ofstream output(out, std::ios::binary);
    output.exceptions(std::ios::badbit | std::ios::failbit);
    std::vector<std::ifstream> inputs;
    std::priority_queue<Cursor,std::vector<Cursor>,Greater> heap(Greater{ranked});
    for (int k=first; k<argc; ++k) {
        inputs.emplace_back(argv[k],std::ios::binary);
        if (!inputs.back()) throw std::runtime_error("missing run " + std::string(argv[k]));
        Pair x;
        if (read_pair(inputs.back(),x)) heap.push({x,inputs.size()-1});
    }
    uint64_t selected=0, conflicts=0, unique=0, tokens=0;
    Pair pending{};
    while (!heap.empty()) {
        Cursor cur=heap.top();
        heap.pop();
        Pair x=cur.value, next;
        if (read_pair(inputs[cur.source],next)) heap.push({next,cur.source});
        if (!select) {
            if (ranked) put(output,x);
            else {
                if (pending.count && pending.key!=x.key) { put(output,pending); pending.count=0; }
                pending.key=x.key;
                pending.count+=x.count;
            }
            continue;
        }
        ++unique;
        tokens+=x.count;
        bool collision=false;
        std::array<size_t,8> rows;
        for (size_t h=0; h<8; ++h) {
            int64_t row=x.key%sizes[h];
            if (row<0) row+=sizes[h];
            rows[h]=static_cast<size_t>(row);
            auto& n=histogram[h][rows[h]];
            if (x.count>std::numeric_limits<uint32_t>::max()-n) throw std::runtime_error("row count overflow");
            n+=static_cast<uint32_t>(x.count);
            collision |= used[h][rows[h]];
        }
        if (selected>=goal) continue;
        if (collision) { ++conflicts; continue; }
        put(output,x.key);
        ++selected;
        for (size_t h=0; h<8; ++h) used[h][rows[h]]=true;
    }
    if (!ranked && pending.count) put(output,pending);
    output.close();
    if (select) {
        std::ofstream hist(out+".hist",std::ios::binary);
        hist.exceptions(std::ios::badbit|std::ios::failbit);
        for (auto& v:histogram) hist.write(reinterpret_cast<const char*>(v.data()),v.size()*sizeof(uint32_t));
        hist.close();
        std::cout<<unique<<" "<<selected<<" "<<conflicts<<" "<<unique-selected-conflicts<<" "<<tokens<<"\n";
    }
}
int main(int argc,char** argv) {
    try {run(argc,argv);return 0;}
    catch(const std::exception& e) {std::cerr<<e.what()<<"\n";return 1;}
}
