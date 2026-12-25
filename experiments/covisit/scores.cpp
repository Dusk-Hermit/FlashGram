// Exact per-row ranked co-visitation without a rows-by-rows matrix. For every
// incidence class keep just its cumulative histogram: #partners present in >=k
// of its segments. Process the target classes in cache-sized tiles. DFS prefixes
// share work; adding a segment increments just one cumulative bin per target.
#include "../stream.hpp"
#include <atomic>
#include <chrono>
#include <omp.h>
int main(int argc, char **argv) {
    if (argc != 2)
        return 2;
    std::string p = argv[1];
    Mapped<U> po(p + ".po"), docs(p + ".docs"), so(p + ".so"), sc(p + ".sc_dfs"), order(p + ".dfs"),
        mem(p + ".members");
    U n = order.count, ns = so.count - 1;
    constexpr U tile = 65536, batch = 1024;
    U tiles = (n + tile - 1) / tile;
    std::vector<U> slices(size_t(tiles + 1) * ns), weight(n), df(n), prefix(n + 1);
#pragma omp parallel for schedule(dynamic, 64)
    for (U s = 0; s < ns; s++) {
        U j = so.p[s];
        for (U t = 0; t <= tiles; t++) {
            while (j < so.p[s + 1] && sc.p[j] / tile < t)
                j++;
            slices[size_t(t) * ns + s] = j;
        }
    }
    std::vector<L> dest(n + 1);
    for (U a = 0; a < n; a++) {
        U c = order.p[a];
        df[a] = po.p[c + 1] - po.p[c];
        dest[a + 1] = dest[a] + df[a];
        weight[a] = mem.p[c + 1] - mem.p[c];
        if (a % batch) {
            U prev = order.p[a - 1], k = 0;
            while (k < std::min(df[a], df[a - 1]) && docs.p[po.p[c] + k] == docs.p[po.p[prev] + k])
                k++;
            prefix[a] = k;
        }
    }
    // Output is in DFS order; the kth element (k starts at 1) counts partners with co-count >= k.
    Mapped<U> result(p + ".cumulative", dest.back());
    std::ofstream off(p + ".ho", std::ios::binary);
    off.write((char *)dest.data(), dest.size() * sizeof(L));
    off.close();
    U max_df = *std::max_element(df.begin(), df.end());
    std::atomic<U> finished{0};
    L n_batches = (n + batch - 1) / batch;
    auto now = std::chrono::steady_clock::now();
#pragma omp parallel
    {
        std::vector<U> scores(tile), hist(max_df + 1), weight_tile(tile);
// Spread high-cost and low-cost ranges across the run.
#pragma omp for schedule(dynamic, 1)
        for (L job = 0; job < n_batches; job++) {
            L b = job % 2 ? n_batches - 1 - job / 2 : job / 2;
            U lo = b * batch, hi = std::min<U>(n, lo + batch);
            auto out = result.p + dest[lo];
            std::fill(out, out + dest[hi] - dest[lo], 0u);
            for (U t = 0; t < tiles; t++) {
                const U *begin = slices.data() + size_t(t) * ns, *end = begin + ns;
                std::copy_n(weight.data() + size_t(t) * tile, std::min<U>(tile, n - t * tile),
                            weight_tile.data());
                auto apply = [&](U s, bool add) {
                    if (add)
                        for (U j = begin[s]; j < end[s]; j++) {
                            U y = sc.p[j] & (tile - 1);
                            hist[++scores[y]] += weight_tile[y];
                        }
                    else
                        for (U j = begin[s]; j < end[s]; j++) {
                            U y = sc.p[j] & (tile - 1);
                            hist[scores[y]--] -= weight_tile[y];
                        }
                };
                for (U a = lo; a < hi; a++) {
                    U before = prefix[a], after = prefix[a + 1], d = df[a], c = order.p[a];
                    auto doc = docs.p + po.p[c];
                    U persistent = std::max(before, after);
                    U depth = persistent < d ? d - 1 : d;
                    for (U k = before; k < depth; k++)
                        apply(doc[k], true);
                    U *line = result.p + dest[a];
                    for (U k = 1; k <= depth; k++)
                        line[k - 1] += hist[k];
                    if (depth < d) {
                        U s = doc[depth];
                        for (U j = begin[s]; j < end[s]; j++) {
                            U y = sc.p[j] & (tile - 1);
                            line[scores[y]] += weight_tile[y];
                        }
                    }
                    for (U k = depth; k > after; k--)
                        apply(doc[k - 1], false);
                }
            }
            for (U a = lo; a < hi; a++)
                for (L k = dest[a]; k < dest[a + 1]; k++) {
                    if (!result.p[k] || (k + 1 < dest[a + 1] && result.p[k] < result.p[k + 1]))
                        std::abort();
                    result.p[k]--; // x itself contributes at every threshold.
                }
            U done = ++finished;
            if (done % 100 == 0 || done == n_batches) {
#pragma omp critical
                std::cerr
                    << done << '/' << n_batches << " batches "
                    << std::chrono::duration<double>(std::chrono::steady_clock::now() - now).count()
                    << "s\n";
            }
        }
    }
}
