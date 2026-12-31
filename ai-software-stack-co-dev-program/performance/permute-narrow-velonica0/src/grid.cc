// grid ROUNDS TARGET_US: CSV mode,bytes,rows,cols,impl,round,ns. Compares scalar, current RVV (old) and patched RVV (new); checks every output.
#include "spert_arch_info.h"
#include <spe_kernel_cxx_helper.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <riscv_vector.h>
namespace mlir::speir::spekernel::rvv { spe_permute_function_def new_permute(uint64_t, size_t); }
using namespace mlir::speir::spekernel; using namespace mlir::speir;
static double now() { return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int c, char ** v) {
    if (c < 3) return 1;
    const int R = atoi(v[1]); const double tg = atof(v[2]) * 1000;
    SpineArchInfoDef a; a.value = 0; a.fields.vector_info = __riscv_vlenb(); a.fields.core_ext_info.fields.rvv = 1;
    const size_t P = 16u << 20; std::vector<uint8_t> x(P + (1 << 20)), o(P + (1 << 20));
    for (size_t i = 0; i < x.size(); i++) x[i] = i * 131 + i / 251;
    size_t cur = 0; long bad = 0, shapes = 0; const char * nm[3] = { "scalar", "old", "new" };
    std::puts("mode,bytes,rows,cols,impl,round,ns");
    for (int64_t b : { 1, 2, 4, 8 }) {
        spe_permute_function_def f[3] = { get_spe_permute_function(0, b), get_spe_permute_function(a.value, b), rvv::new_permute(a.value, b) };
        for (int64_t n : { 1, 2, 3, 4, 5, 8, 12, 16, 24 }) for (int64_t m : { 2, 4, 8, 16, 32, 64, 256, 1024, 4096, 16384 }) {
            const size_t z = m * n * b, st = (z + 63) & ~63ul; if (z > (1u << 20)) continue; shapes++;
            std::array<int64_t, 2> is{ n * b, b }, os{ m * b, b }, sz{ m, n };
            std::vector<uint8_t> ref(z); f[0](x.data(), 0, is, ref.data(), 0, os, sz, nullptr);
            for (int j = 1; j < 3; j++) { std::fill(o.begin(), o.begin() + z + 64, 0xEE); f[j](x.data(), 0, is, o.data(), 0, os, sz, nullptr);
                bool ok = !memcmp(ref.data(), o.data(), z); for (int i = 0; i < 64; i++) ok &= o[z + i] == 0xEE;
                if (!ok) { bad++; std::fprintf(stderr, "MISMATCH %s b=%ld m=%ld n=%ld\n", nm[j], (long) b, (long) m, (long) n); } }
            for (int cold = 0; cold < 2; cold++) { if (cold && m > 1024) continue;
                auto run = [&](auto & g, long k) { double t = now(); for (long i = 0; i < k; i++) { if (cold) { cur += st; if (cur >= P) cur = 0; } size_t q = cold ? cur : 0; g(x.data() + q, 0, is, o.data() + q, 0, os, sz, nullptr); } return (now() - t) / k; };
                long k[3]; for (int j = 0; j < 3; j++) { run(f[j], 2); k[j] = std::max(1., tg / run(f[j], 5)); }
                for (int r = 0; r < R; r++) for (int q = 0; q < 3; q++) { int j = r & 1 ? 2 - q : q; std::printf("%s,%ld,%ld,%ld,%s,%d,%.2f\n", cold ? "cold" : "hot", (long) b, (long) m, (long) n, nm[j], r, run(f[j], k[j])); } } } }
    std::fprintf(stderr, "shapes %ld mismatches %ld\n", shapes, bad); return bad != 0;
}
