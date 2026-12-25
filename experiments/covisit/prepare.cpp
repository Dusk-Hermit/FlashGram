// Run in order-geometry/40b; input token windows include compressed historical tokens.
#include "../order/geometry.hpp"
#include "../replay_lru.hpp"
#include <memory>
#include <parallel/algorithm>

template <class T> void save(const fs::path &path, const std::vector<T> &v) {
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char *>(v.data()), v.size() * sizeof(T));
    if (!out)
        throw std::runtime_error(path.string());
}
constexpr L tri = L(1) << 63, mask21 = (L(1) << 21) - 1;
L hash_tuple(const Geometry &g, L k) {
    L hash = (k & mask21) * g.mult[0] ^ ((k >> 21) & mask21) * g.mult[1];
    return k & tri ? hash ^ ((k >> 42) & mask21) * g.mult[2] : hash;
}
struct Occ {
    L key;
    unsigned char miss;
};
struct Mode {
    std::vector<U> df, best_n;
    std::vector<L> best;
    std::array<L, 2> hot{};
    std::array<U, 2> hot_n{};
    Mode(U n) : df(n), best_n(n), best(n) {}
};
int main(int argc, char **argv) try {
    if (argc != 2)
        throw std::runtime_error("expected output directory");
    fs::path out = argv[1];
    Geometry g;
    Stream stream("original/test");
    Mapped<U> rank("original/rank.bin"), mult("original/test.mult"), tokens("../original.tokens");
    Mapped<Segment> ix("../original.index");
    if (ix.count != stream.index.count || rank.count != g.rows || mult.count != stream.ids.count)
        throw std::runtime_error("geometry");
    Lru cache(rank, 100000, 100000);
    std::vector<uint8_t> missing(stream.ids.count);
    L refs = 0, missrefs = 0;
    for (auto sess : stream.order(2511)) {
        auto [begin, end] = stream.sessions[sess];
        for (size_t i = begin; i < end; i++) {
            auto s = stream.index.p[i];
            for (L j = s.offset; j < s.offset + s.size; j++) {
                U r = stream.ids.p[j], old = cache.state[r];
                refs += mult.p[j];
                missing[j] = (old == 0);
                if (!old)
                    missrefs += mult.p[j];
                if (old != absent)
                    cache.touch(r, old);
            }
            cache.finish_segment();
        }
    }
    std::cout << "refs " << refs << " missrefs " << missrefs << std::endl;
    Mode all(g.rows), miss(g.rows);
    std::vector<U> miss_stamp(g.rows, absent);
    std::vector<L> keys;
    std::vector<Occ> occ;
    std::vector<L> offsets[2] = {{0}, {0}};
    std::ofstream events[2];
    for (int m = 0; m < 2; m++)
        events[m].open(out / (std::to_string(m) + ".rows"), std::ios::binary);
    std::vector<U> mr;
    for (U i = 0; i < ix.count; i++) {
        auto s = stream.index.p[i], t = ix.p[i];
        if (s.session != t.session || s.tokens != t.tokens)
            throw std::runtime_error("input alignment");
        mr.clear();
        for (L j = s.offset; j < s.offset + s.size; j++) {
            U r = stream.ids.p[j];
            all.df[r]++;
            if (missing[j]) {
                miss_stamp[r] = i;
                miss.df[r]++;
                mr.push_back(r);
            }
        }
        events[0].write((char *)(stream.ids.p + s.offset), s.size * 4);
        events[1].write((char *)mr.data(), mr.size() * 4);
        offsets[0].push_back(offsets[0].back() + s.size);
        offsets[1].push_back(offsets[1].back() + mr.size());
        keys.clear();
        const U *p = tokens.p + t.offset + 3;
        for (int j = 0; j < int(t.tokens); j++) {
            if ((p[j] | p[j - 1] | p[j - 2]) > mask21)
                throw std::runtime_error("token exceeds tuple key");
            L k = L(p[j]) | (L(p[j - 1]) << 21);
            keys.push_back(k);
            keys.push_back(tri | k | (L(p[j - 2]) << 42));
        }
        std::sort(keys.begin(), keys.end());
        keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
        for (L k : keys) {
            U mask = 0, col = (k & tri) ? 8 : 0;
            L h = hash_tuple(g, k);
            for (U j = 0; j < 8; j++)
                if (miss_stamp[g.id(h, col + j)] == i)
                    mask |= 1 << j;
            occ.push_back({k, static_cast<unsigned char>(mask)});
        }
    }
    for (int m = 0; m < 2; m++) {
        events[m].close();
        if (!events[m])
            throw std::runtime_error("writing events");
    }
    __gnu_parallel::sort(occ.begin(), occ.end(), [](auto a, auto b) { return a.key < b.key; });
    for (size_t i = 0; i < occ.size();) {
        L k = occ[i].key;
        U o = bool(k & tri);
        L h = hash_tuple(g, k);
        std::array<U, 8> hist{};
        U any = 0;
        size_t j = i;
        while (j < occ.size() && occ[j].key == k) {
            U m = occ[j++].miss;
            any += bool(m);
            while (m) {
                hist[__builtin_ctz(m)]++;
                m &= m - 1;
            }
        }
        for (int mode = 0; mode < 2; mode++) {
            auto &data = mode ? miss : all;
            U n = mode ? any : j - i;
            if (n > data.hot_n[o]) {
                data.hot_n[o] = n;
                data.hot[o] = k;
            }
            for (U hd = 0; hd < 8; hd++) {
                U r = g.id(h, o * 8 + hd), count = mode ? hist[hd] : n;
                if (count > data.best_n[r]) {
                    data.best_n[r] = count;
                    data.best[r] = k;
                }
            }
        }
        i = j;
    }
    std::ofstream meta(out / "hottest.tsv");
    meta << "mode\torder\tsegments\tkey\trow_ids\n";
    for (int m = 0; m < 2; m++) {
        auto &d = m ? miss : all;
        auto prefix = (out / std::to_string(m)).string();
        save(prefix + ".df", d.df);
        save(prefix + ".best", d.best);
        save(prefix + ".best_n", d.best_n);
        save(prefix + ".offsets", offsets[m]);
        for (U r = 0; r < g.rows; r++)
            if ((d.df[r] > 0) != (d.best_n[r] > 0) || d.best_n[r] > d.df[r])
                throw std::runtime_error("tuple support mismatch");
        for (int o = 0; o < 2; o++) {
            L key = d.hot[o];
            meta << m << '\t' << o + 2 << '\t' << d.hot_n[o] << '\t' << key << '\t';
            for (int j = 0; j < 8; j++)
                meta << (j ? "," : "") << g.id(hash_tuple(g, key), 8 * o + j);
            meta << '\n';
        }
    }
    std::cout << "prepared " << ix.count << " segments" << std::endl;
} catch (std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
