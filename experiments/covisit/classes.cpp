// Collapse exactly identical incidence vectors; all members have the same partner-count histogram.
#include "../stream.hpp"
#include <parallel/algorithm>

template <class T> void writev(const std::string &f, const std::vector<T> &v) {
    std::ofstream out(f, std::ios::binary);
    out.write((char *)v.data(), v.size() * sizeof(T));
    if (!out)
        throw std::runtime_error(f);
}
int main(int argc, char **argv) {
    if (argc != 2)
        return 2;
    std::string p = argv[1];
    Mapped<U> rows(p + ".rows"), df(p + ".df");
    Mapped<L> offs(p + ".offsets");
    std::vector<U> end(df.count + 1), cursor, docs(rows.count), ids;
    std::vector<L> hash(df.count, 1469598103934665603ull);
    for (U r = 0; r < df.count; r++) {
        end[r + 1] = end[r] + df.p[r];
        if (df.p[r])
            ids.push_back(r);
    }
    if (end.back() != rows.count)
        throw std::runtime_error("posting size");
    cursor = end;
    for (U s = 0; s + 1 < offs.count; s++) {
        for (L j = offs.p[s]; j < offs.p[s + 1]; j++) {
            U r = rows.p[j];
            docs[cursor[r]++] = s;
            hash[r] = (hash[r] ^ s) * 1099511628211ull;
        }
    }
    auto equal = [&](U a, U b) {
        return df.p[a] == df.p[b] &&
               std::equal(docs.begin() + end[a], docs.begin() + end[a + 1], docs.begin() + end[b]);
    };
    __gnu_parallel::sort(ids.begin(), ids.end(), [&](U a, U b) {
        if (hash[a] != hash[b])
            return hash[a] < hash[b];
        if (df.p[a] != df.p[b])
            return df.p[a] < df.p[b];
        if (equal(a, b))
            return a < b;
        return std::lexicographical_compare(docs.begin() + end[a], docs.begin() + end[a + 1],
                                            docs.begin() + end[b], docs.begin() + end[b + 1]);
    });
    std::vector<U> cls(df.count, absent), po{0}, members{0}, post, weights(offs.count - 1);
    L work = 0;
    for (size_t i = 0; i < ids.size();) {
        U r = ids[i], c = members.size() - 1;
        post.insert(post.end(), docs.begin() + end[r], docs.begin() + end[r + 1]);
        for (U j = end[r]; j < end[r + 1]; j++)
            weights[docs[j]]++;
        size_t j = i;
        do {
            cls[ids[j++]] = c;
        } while (j < ids.size() && hash[r] == hash[ids[j]] && equal(r, ids[j]));
        members.push_back(j);
        po.push_back(post.size());
        i = j;
    }
    std::vector<U> segstart{0}, segclass(post.size());
    for (U w : weights) {
        segstart.push_back(segstart.back() + w);
        work += L(w) * w;
    }
    auto ptr = segstart;
    for (U c = 0; c + 1 < po.size(); c++)
        for (U j = po[c]; j < po[c + 1]; j++)
            segclass[ptr[post[j]]++] = c;
    std::vector<U> anchors(members.size() - 1), primary(anchors.size());
    std::iota(anchors.begin(), anchors.end(), 0);
    L reduced = 0;
    for (U c : anchors) {
        U best = post[po[c]];
        for (U j = po[c]; j < po[c + 1]; j++) {
            auto s = post[j];
            reduced += weights[s];
            if (weights[s] > weights[best])
                best = s;
        }
        primary[c] = best;
        reduced -= weights[best];
    }
    __gnu_parallel::sort(anchors.begin(), anchors.end(), [&](U a, U b) {
        return primary[a] != primary[b] ? primary[a] < primary[b] : a < b;
    });
    std::cout << "active " << ids.size() << " classes " << anchors.size() << " distinct incidences "
              << post.size() << " pair work " << work << " after primary " << reduced << std::endl;
    writev(p + ".class", cls);
    writev(p + ".members", members);
    writev(p + ".ids", ids);
    writev(p + ".po", po);
    writev(p + ".post", post);
    writev(p + ".so", segstart);
    writev(p + ".sc", segclass);
    writev(p + ".primary", primary);
    writev(p + ".anchors", anchors);
}
