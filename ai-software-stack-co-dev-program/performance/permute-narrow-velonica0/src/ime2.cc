// ime2 LABEL ROUND TARGET_US: 16-row 4-byte permute through the IME2 factory. CSV mode,label,cols,round,ns; output checked against scalar.
// hot: data in cache. cold: walks 16 MiB back to back. gap: the same with 64 unused bytes between calls.
#include "spert_arch_info.h"
#include <spe_kernel_cxx_helper.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <riscv_vector.h>
using namespace mlir::speir::spekernel; using namespace mlir::speir;
static double now() { return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int c, char ** v) {
    if (c < 4) return 1; const double tg = atof(v[3]) * 1000;
    SpineArchInfoDef a; a.value = 0; a.fields.vector_info = __riscv_vlenb(); a.fields.core_ext_info.fields.rvv = 1; a.fields.core_ext_info.fields.ime = (uint8_t) (1 << 1) /* SPE_ARCH_IME2 */;
    auto f = get_spe_permute_function(a.value, 4), s = get_spe_permute_function(0, 4); if (!f) return 2;
    const size_t P = 16u << 20; std::vector<uint8_t> x(P + 65536), o(P + 65536); for (size_t i = 0; i < x.size(); i++) x[i] = i * 131 + i / 251;
    size_t cur = 0; int bad = 0;
    const int64_t m = 16; for (int64_t n = 1; n <= 16; n++) {
        const size_t z = m * n * 4, base = (z + 63) & ~63ul; std::array<int64_t, 2> is{ n * 4, 4 }, os{ m * 4, 4 }, sz{ m, n }; std::vector<uint8_t> ref(z);
        s(x.data(), 0, is, ref.data(), 0, os, sz, nullptr); std::fill(o.begin(), o.begin() + z + 64, 0xEE); f(x.data(), 0, is, o.data(), 0, os, sz, nullptr);
        bool ok = !memcmp(ref.data(), o.data(), z); for (int i = 0; i < 64; i++) ok &= o[z + i] == 0xEE; if (!ok) { bad++; fprintf(stderr, "MISMATCH %ld %ld\n", (long) m, (long) n); }
        for (int cold = 0; cold < 3; cold++) { const size_t st = base + (cold == 2 ? 64 : 0); auto run = [&](long k) { double t = now(); for (long i = 0; i < k; i++) { if (cold) { cur += st; if (cur >= P) cur = 0; } size_t q = cold ? cur : 0; f(x.data() + q, 0, is, o.data() + q, 0, os, sz, nullptr); } return (now() - t) / k; };
            run(20); long k = std::max(1., tg / run(20)); run(k); printf("%s,%s,%ld,%s,%.2f\n", cold == 2 ? "gap" : cold ? "cold" : "hot", v[1], (long) n, v[2], run(k)); } }
    return bad != 0; }
