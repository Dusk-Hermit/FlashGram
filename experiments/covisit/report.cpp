#include "../order/geometry.hpp"
#include <iomanip>
#include <parallel/algorithm>
#include <set>
int main(int argc, char **argv) {
    if (argc != 2)
        return 2;
    std::string p = argv[1];
    Mapped<U> df(p + ".df"), order(p + ".dfs"), mem(p + ".members"), ids(p + ".ids"),
        cum(p + ".cumulative");
    Mapped<L> ho(p + ".ho");
    U n = order.count, active = ids.count;
    std::vector<U> ranked(ids.p, ids.p + active);
    __gnu_parallel::sort(ranked.begin(), ranked.end(), [&](U a, U b) {
        return df.p[a] != df.p[b] ? df.p[a] > df.p[b] : scramble(a) < scramble(b);
    });
    Mapped<uint8_t> quartile(p + ".quartile", df.count);
    for (U i = 0; i < active; i++)
        quartile.p[ranked[i]] = L(i) * 4 / active;
    std::array<std::vector<L>, 8> ends;
    std::array<L, 8> nrow{}, weight{}, single{}, top_mass{}, total_mass{};
    std::array<U, 8> min_df, max_df{};
    min_df.fill(absent);
    for (auto &v : ends)
        v.resize(active + 1);
    Mapped<U> cuts(p + ".cuts", size_t(n) * 3);
    for (U a = 0; a < n; a++) {
        U c = order.p[a], d = ho.p[a + 1] - ho.p[a];
        const U *hist = cum.p + ho.p[a];
        U partners = hist[0], k = std::min<U>(partners, 15), cut = 0;
        if (k)
            cut = std::upper_bound(hist, hist + d, k, std::greater<U>()) - hist;
        U above = cut < d ? hist[cut] : 0, tied = cut ? hist[cut - 1] - above : 0;
        cuts.p[3ull * c] = cut;
        cuts.p[3ull * c + 1] = k - above;
        cuts.p[3ull * c + 2] = tied;
        std::array<U, 4> count{};
        for (U i = mem.p[c]; i < mem.p[c + 1]; i++)
            count[quartile.p[ids.p[i]]]++;
        L m = 0, tm = 0;
        for (U j = 0; j < d; j++) {
            m += hist[j];
            tm += std::min<U>(15, hist[j]);
        }
        for (U q = 0; q < 4; q++)
            if (count[q]) {
                for (U g = q; g < (d >= 10 ? 8u : 4u); g += 4) {
                    nrow[g] += count[q];
                    weight[g] += L(count[q]) * d;
                    if (d == 1)
                        single[g] += count[q];
                    min_df[g] = std::min(min_df[g], d);
                    max_df[g] = std::max(max_df[g], d);
                    total_mass[g] += L(count[q]) * m;
                    top_mass[g] += L(count[q]) * tm;
                    for (U j = 0; j < d; j++)
                        ends[g][hist[j]] += count[q];
                }
            }
    }
    std::set<U> ranks;
    for (U j = 1; j <= 128; j++)
        ranks.insert(j);
    for (double j = 128; j < active; j *= 1.035)
        ranks.insert(U(j));
    for (U j : std::initializer_list<U>{256, 512, 1000, 1024, 4096, 10000, 16384, 65536, 100000, 1000000,
                                        10000000, active})
        if (j <= active)
            ranks.insert(j);
    std::ofstream curve(p + ".curves.csv"), groups(p + ".groups.csv");
    curve << "quartile,min_support,rank,probability\n" << std::setprecision(12);
    groups
        << "quartile,min_support,rows,events,singleton_rows,min_df,max_df,top15_coevents,all_coevents\n";
    for (U g = 0; g < 8; g++) {
        groups << g % 4 + 1 << ',' << (g < 4 ? 1 : 10) << ',' << nrow[g] << ',' << weight[g] << ','
               << single[g] << ',' << (nrow[g] ? min_df[g] : 0) << ',' << max_df[g] << ',' << top_mass[g]
               << ',' << total_mass[g] << '\n';
        if (!nrow[g])
            continue;
        L sum = 0;
        for (U i = active; i > 0; i--) {
            sum += ends[g][i];
            ends[g][i] = sum;
        }
        // The full integer numerator at every partner rank is retained for exact reconstruction.
        std::ofstream f(p + ".curve-" + std::to_string(g) + ".u64", std::ios::binary);
        f.write((char *)(ends[g].data() + 1), active * sizeof(L));
        if (!f)
            throw std::runtime_error("curve write");
        for (auto r : ranks)
            curve << g % 4 + 1 << ',' << (g < 4 ? 1 : 10) << ',' << r << ','
                  << double(ends[g][r]) / weight[g] << '\n';
    }
}
