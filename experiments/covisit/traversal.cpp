// Order equivalent-row classes by their largest segments first. Adjacent anchors then
// share large prefixes and the scorer can update co-counts only for the changed suffix.
#include "../stream.hpp"
#include <omp.h>
#include <parallel/algorithm>
template <class T> void dump(std::string f, const std::vector<T> &v) {
    std::ofstream o(f, std::ios::binary);
    o.write((char *)v.data(), sizeof(T) * v.size());
    if (!o)
        throw std::runtime_error(f);
}
int main(int argc, char **argv) {
    if (argc != 2)
        return 2;
    std::string p = argv[1];
    Mapped<U> po(p + ".po"), post(p + ".post"), so(p + ".so"), sc(p + ".sc");
    U n = po.count - 1, S = so.count - 1;
    std::vector<U> docs(post.p, post.p + post.count), order(n), inv(n);
    std::iota(order.begin(), order.end(), 0);
    auto bigger = [&](U a, U b) {
        U na = so.p[a + 1] - so.p[a], nb = so.p[b + 1] - so.p[b];
        return na != nb ? na > nb : a < b;
    };
#pragma omp parallel for schedule(dynamic, 2048)
    for (U c = 0; c < n; c++)
        std::sort(docs.begin() + po.p[c], docs.begin() + po.p[c + 1], bigger);
    __gnu_parallel::sort(order.begin(), order.end(), [&](U a, U b) {
        return std::lexicographical_compare(docs.begin() + po.p[a], docs.begin() + po.p[a + 1],
                                            docs.begin() + po.p[b], docs.begin() + po.p[b + 1]);
    });
    for (U i = 0; i < n; i++)
        inv[order[i]] = i;
    std::vector<U> list(sc.count);
#pragma omp parallel for schedule(dynamic, 8)
    for (U s = 0; s < S; s++) {
        for (U j = so.p[s]; j < so.p[s + 1]; j++)
            list[j] = inv[sc.p[j]];
        std::sort(list.begin() + so.p[s], list.begin() + so.p[s + 1]);
    }
    // Runs allow whole dense ranges of classes to be copied or incremented together.
    dump(p + ".dfs", order);
    dump(p + ".inv", inv);
    dump(p + ".docs", docs);
    dump(p + ".sc_dfs", list);
    L transitions = 0;
    for (U i = 0; i < n; i++) {
        U c = order[i], prev = i ? order[i - 1] : 0, a = po.p[c], b = po.p[prev];
        if (i % 2048)
            while (a < po.p[c + 1] && b < po.p[prev + 1] && docs[a] == docs[b]) {
                a++;
                b++;
            }
        for (; a < po.p[c + 1]; a++) {
            U s = docs[a];
            transitions += so.p[s + 1] - so.p[s];
        }
    }
    std::cout << "suffix additions " << transitions << std::endl;
}
