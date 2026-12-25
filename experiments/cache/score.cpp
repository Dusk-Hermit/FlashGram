#include "geometry.hpp"
#include "replay_lru.hpp"

int main(int argc, char** argv) try {
    const bool count_reads = argc == 5 && std::string(argv[4]) == "--natural-2k";
    if (argc != 4 && !count_reads)
        throw std::runtime_error("expected total_rows dynamic_percent seed [--natural-2k]");
    U capacity = std::stoul(argv[1]), dynamic_pct = std::stoul(argv[2]), seed = std::stoul(argv[3]);
    if (dynamic_pct > 100) throw std::runtime_error("dynamic percent exceeds 100");
    Geometry g; Stream stream("original/test");
    Mapped<U> rank("rank.bin"), mult("original/test.mult");
    if (rank.count != g.rows || stream.sessions.size()!=7909 || stream.index.count!=71230 || capacity > rank.count || mult.count != stream.ids.count)
        throw std::runtime_error("incompatible geometry");
    struct Turn {U start,len;};
    Mapped<Turn> turns("../decode.index"); Mapped<U> decode("decode.ids");
    L fd=0,dd=0,md=0;
    U fixed = L(capacity) * (100 - dynamic_pct) / 100;
    Lru cache(rank, fixed, capacity - fixed);
    L fixed_hits = 0, dynamic_hits = 0, misses = 0, refs = 0;
    const U rows_per_unit = 2048 / g.width;
    std::vector<U> last_segment(count_reads ? (rank.count + rows_per_unit - 1) / rows_per_unit : 0, absent);
    L unique_misses = 0, commands = 0;
    for (auto session : stream.order(seed)) {
        auto [begin, end] = stream.sessions[session];
        for (size_t i = begin; i < end; ++i) {
            auto seg = stream.index.p[i];
            for (L j = 0; j < seg.size; ++j) {
                const L pos = seg.offset + j;
                const U row = stream.ids.p[pos], weight = mult.p[pos];
                if (j + 48 < seg.size) {
                    U next = stream.ids.p[pos + 48];
                    __builtin_prefetch(cache.state.data() + next, 1, 1);
                    if (count_reads) __builtin_prefetch(last_segment.data() + next / rows_per_unit, 1, 1);
                }
                const U old = cache.state[row];
                if (old == absent) {
                    fixed_hits += weight;
                } else {
                    if (old) dynamic_hits += weight;
                    else {
                        misses += weight;
                        if (count_reads) {
                            ++unique_misses;
                            auto& last = last_segment[row / rows_per_unit];
                            if (last != i) {
                                last = i;
                                ++commands;
                            }
                        }
                    }
                    if (cache.capacity) cache.touch(row, old);
                }
            }
            cache.finish_segment();
            refs += seg.tokens * g.cols;
            const auto [start,n]=turns.p[i];
            for(U tok=start;tok<start+n;tok++){
                for(U h=0;h<g.cols;h++){
                    L j=L(tok)*g.cols+h;
                    if(j+64<decode.count)__builtin_prefetch(cache.state.data()+decode.p[j+64],1,1);
                    U row=decode.p[j],old=cache.state[row];
                    if(old==absent){++fd;continue;}
                    if(old)++dd;
                    else ++md;
                    if(cache.capacity)cache.touch(row,old);
                }
                cache.finish_segment();
            }
        }
    }
    if(fd+dd+md!=26930553ULL*g.cols)throw std::runtime_error("decode total");
    refs+=fd+dd+md;fixed_hits+=fd;dynamic_hits+=dd;misses+=md;unique_misses+=md;commands+=md;
    if (refs != 76955362ULL * g.cols || refs != fixed_hits + dynamic_hits + misses)
        throw std::runtime_error("reference accounting mismatch");
    std::cout << capacity << ',' << dynamic_pct << ',' << seed << ',' << fixed << ','
              << capacity-fixed << ',' << refs << ',' << fixed_hits << ',' << dynamic_hits << ',' << misses;
    if (count_reads) std::cout << ',' << unique_misses << ',' << commands << ',' <<fd<<','<<dd<<','<<md;
    std::cout << '\n';
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
