// Independent all-row mass invariant and a direct partner census at various support levels.
#include "../stream.hpp"
#include <omp.h>
int main(int argc, char **argv) {
    if (argc != 2)
        return 2;
    std::string p = argv[1];
    Mapped<U> df(p + ".df"), cls(p + ".class"), po(p + ".po"), post(p + ".post"), rows(p + ".rows"),
        inv(p + ".inv"), cum(p + ".cumulative");
    Mapped<L> ho(p + ".ho"), offset(p + ".offsets");
    L mass = 0;
#pragma omp parallel for reduction(+ : mass)
    for (U c = 0; c < po.count - 1; c++) {
        U a = inv.p[c];
        L expected = 0, observed = 0;
        for (U j = po.p[c]; j < po.p[c + 1]; j++) {
            U s = post.p[j];
            expected += offset.p[s + 1] - offset.p[s] - 1;
        }
        for (L j = ho.p[a]; j < ho.p[a + 1]; j++)
            observed += cum.p[j];
        if (expected != observed) {
            std::cerr << c << " invalid histogram mass " << expected << " " << observed << '\n';
            std::abort();
        }
        mass += expected;
    }
    std::vector<U> counts(df.count), touched;
    for (U target : {1, 2, 4, 8, 16, 64, 128, 256, 1024}) {
        U x = 0;
        while (x < df.count && df.p[x] != target)
            x++;
        if (x == df.count)
            continue;
        U c = cls.p[x], a = inv.p[c];
        std::vector<U> exact(target + 1);
        for (U j = po.p[c]; j < po.p[c + 1]; j++) {
            U s = post.p[j];
            for (L e = offset.p[s]; e < offset.p[s + 1]; e++) {
                U y = rows.p[e];
                if (y != x && !counts[y]++)
                    touched.push_back(y);
            }
        }
        for (U y : touched) {
            exact[counts[y]]++;
            counts[y] = 0;
        }
        touched.clear();
        U total = 0;
        for (U k = target; k > 0; k--) {
            total += exact[k];
            if (total != cum.p[ho.p[a] + k - 1])
                throw std::runtime_error("direct rank histogram mismatch");
        }
    }
    std::cout << "validated all " << po.count - 1
              << " incidence classes, degrees and direct histograms; checksum " << mass << std::endl;
}
