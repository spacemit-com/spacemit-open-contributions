// LD_PRELOAD shim over get_spe_permute_function. PERM=new swaps the generic RVV kernel; PERM_STAT=1 prints time per shape.
#include "spert_arch_info.h"
#include <spe_kernel_cxx_helper.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <map>
#include <mutex>
#include <tuple>
namespace mlir::speir::spekernel {
namespace rvv { spe_permute_function_def new_permute(uint64_t march, size_t bytes); }
struct Stat { std::mutex mu; std::map<std::tuple<size_t,int64_t,int64_t>,std::pair<long,double>> t;
 ~Stat(){ for(auto&[k,v]:t) std::fprintf(stderr,"PERM b=%zu m=%ld n=%ld calls=%ld total_ms=%.3f\n",std::get<0>(k),(long)std::get<1>(k),(long)std::get<2>(k),v.first,v.second);} };
static Stat stat;
__attribute__((visibility("default"))) spe_permute_function_def get_spe_permute_function(const uint64_t march, const size_t b) {
  using F = spe_permute_function_def (*)(uint64_t, size_t);
  static F next = (F) dlsym(dlopen("libspacemit_core.so.2", RTLD_NOLOAD | RTLD_LAZY), "_ZN4mlir5speir9spekernel24get_spe_permute_functionEmm");
  SpineArchInfoDef a; a.value = march; const char * e = getenv("PERM");
  if (!next) { std::fprintf(stderr, "shim: original not found\n"); abort(); }
  auto f = next(march, b);
  if (e && !strcmp(e, "new") && !a.fields.core_ext_info.fields.ime && a.fields.core_ext_info.fields.rvv) f = rvv::new_permute(march, b);
  if (!getenv("PERM_STAT")) return f;
  return [f, b](void * in, int64_t io, const std::array<int64_t,2> & is, void * out, int64_t oo, const std::array<int64_t,2> & os, const std::array<int64_t,2> & sz, void * c) {
    auto t0 = std::chrono::steady_clock::now(); f(in, io, is, out, oo, os, sz, c);
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::lock_guard<std::mutex> l(stat.mu); auto & s = stat.t[{ b, sz[0], sz[1] }]; s.first++; s.second += ms; };
}
}
