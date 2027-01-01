// PK22: render_size.hpp. Not part of the add-on build.
//   g++ -std=c++17 -O2 -I src tests/render_size_test.cpp -o render_size_test && ./render_size_test
#include "render_size.hpp"
#include <cstdio>
using namespace mgpu::rsize;
static int bad = 0;
static void is(const char *what, const facts &f, unsigned waited, why y, size s = {}) { size o; const why r = choose(f, waited, o); const bool ok = r == y && (y == WAIT || o == s); if (!ok) { ++bad; printf("FAIL: %s: %d, %ux%u\n", what, (int)r, o.w, o.h); } }
int main()
{
    const size out{5120, 2160}, r{3408, 1440}, advice{3413, 1440};
    is("as ever", {r, out, r, r, true, true}, 0, TABLE, r);
    is("cnf, first run: the advice in Width", {advice, out, r, r, true, true}, 0, VECTORS, r);
    is("cnf, second run: the question in the table", {out, advice, r, r, true, true}, 0, VECTORS, r);
    is("cnf, second run, before the first call", {out, advice, {}, {}, false, false}, 0, WAIT);
    is("cnf, second run, before the first call, later", {out, {}, {}, {}, false, false}, 199, WAIT);
    is("no call is ever seen: as before", {out, {}, {}, {}, false, false}, 200, TABLE, out);
    is("nothing known", {{}, {}, {}, {}, false, false}, 5000, WAIT);
    is("KCD2, swapped (R327), vectors in a larger texture", {{2560, 1440}, {1485, 835}, {1485, 835}, {1488, 840}, true, true}, 0, SWAPPED, {1485, 835});
    is("KCD2, swapped, vectors that fit", {{2560, 1440}, {1485, 835}, {1485, 835}, {1485, 835}, true, true}, 0, VECTORS, {1485, 835});
    is("dynamic resolution, a small moment", {{2560, 1440}, {3840, 2160}, {1920, 1080}, {2560, 1440}, true, true}, 0, TABLE, {2560, 1440});
    is("vectors at the output's resolution", {{1920, 1080}, {3840, 2160}, {3840, 2160}, {3840, 2160}, true, false}, 0, TABLE, {1920, 1080});
    is("DLAA", {out, out, out, out, true, true}, 0, TABLE, out);
    is("only a subrect", {{}, out, r, {}, true, true}, 0, SUBRECT, r);
    printf(bad ? "%d FAILED\n" : "all good\n", bad); return bad != 0;
}
