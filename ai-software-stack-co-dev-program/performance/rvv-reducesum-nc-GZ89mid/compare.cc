// SPDX-License-Identifier: MIT
#include "spe_kernel_helper.h"
#include "scalar/spe_kernel_helper.h"
#include <spert.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <cstdio>
#include <cstring>
#include <random>
#include <sched.h>
#include <time.h>
#include <vector>
namespace mlir::speir::spekernel::rvv {
extern decltype(get_spe_reduce_sum_nc_function) get_base;
extern decltype(get_spe_reduce_sum_nc_function) get_previous;
}
using namespace mlir::speir::spekernel;
long now_ns() {
    timespec t{};
    clock_gettime(CLOCK_MONOTONIC_RAW,&t);
    return t.tv_sec*1000000000L+t.tv_nsec;
}
int test(const char *name) {
    int cpu=sched_getcpu();
    const int cap=__riscv_vsetvlmax_e32m8();
    if (name[0]=='A' ? (cpu<8 || cpu>15 || cap!=256) : (cpu!=2 || cap!=64)) return 2;
    SpineCoreInfo info{};
    info.arch_info.fields.vector_info=__riscv_vlenb();
    info.arch_info.fields.core_ext_info.fields.rvv=1;
    auto get=[&](auto ptr){return ptr(info.arch_info.value,typeid(float),typeid(float),EPILOGUE_TYPE_MINMAXCLIP);};
    auto ref = get(scalar::get_spe_reduce_sum_nc_function);
    auto base = get(rvv::get_base);
    const std::array<decltype(base),3> impl{base, get(rvv::get_previous), get(rvv::get_spe_reduce_sum_nc_function)};
    if (!ref || !base || !impl[1] || !impl[2]) return 3;
    std::mt19937 rng(12345);
    spe_epilogue_params_t<float> ep{};
    const float big = std::numeric_limits<float>::max();
    long stress = 0, overlap = 0, exact = 0;
    // The upstream RVV kernel uses lane accumulation. Its result can differ
    // from the double-precision scalar reference on arbitrary FP32 inputs.
    for (int c = 1; c <= 520; ++c) {
        for (int pad : {0, 5}) {
            const int pitch = c + pad;
            for (int n : {1, 3, 4, 7, 8, 9, 16, 17, 24, 25, 33}) {
                std::vector<float> x(n*pitch+2), y(n+2,99), z=y;
                for (auto &v : x) v = (int(rng()%200001)-100000)*1.e-5f;
                auto call = [&](int k, float *input, float *out, int mode) {
                    impl[k](input,8,{4L*pitch,4},out,4,{4,4},c,n,0,mode ? &ep : nullptr);
                };
                for (int mode = 0; mode < 5; ++mode) {
                    ep.parameters.MinMaxClip.f_min_value = mode == 3 ? -0.0f : -0.75f;
                    ep.parameters.MinMaxClip.f_max_value = mode == 3 ? +0.0f : +0.75f;
                    if (mode == 2 && n >= 7) {
                        float *p = x.data()+2;
                        std::fill_n(p,c,-0.f);
                        p[pitch] = NAN;
                        p[pitch*2] = INFINITY;
                        p[pitch*3] = -INFINITY;
                        p[pitch*4] = std::numeric_limits<float>::denorm_min();
                        if (c >= 3) {
                            p[pitch*5] = 1.e20f; p[pitch*5+1] = 1; p[pitch*5+2] = -1.e20f;
                            p[pitch*6] = big; p[pitch*6+1] = big; p[pitch*6+2] = -big;
                            if (n >= 8) { p[pitch*7]=INFINITY; p[pitch*7+1]=-INFINITY; }
                        }
                    }
                    const int clip_mode = mode == 4 ? 0 : mode;
                    call(0,x.data(),y.data(),clip_mode);
                    for (int k : {1,2}) {
                        std::fill(z.begin()+1,z.end()-1, -999);
                        call(k,x.data(),z.data(),clip_mode);
                        if (memcmp(y.data(),z.data(),z.size()*sizeof(float)) || z.front()!=99 || z.back()!=99) {
                            fprintf(stderr,"%s mismatch k=%d c=%d n=%d pad=%d mode=%d\n",name,k,c,n,pad,mode);
                            return 4;
                        }
                    }
                    stress += n;
                }
                if (n == 17 && c <= 128) {
                    // Output overlaps the next input row, so execution order matters.
                    x.resize(x.size()+pitch+n);
                    for (size_t j=0; j<x.size(); ++j) x[j] = (int(j%73)-35) * 0.001f;
                    auto u = x, v = x;
                    call(0,u.data(),u.data()+pitch+1,0);
                    call(2,v.data(),v.data()+pitch+1,0);
                    if (memcmp(u.data(),v.data(),u.size()*sizeof(float))) return 5;
                    overlap += n;
                    for (int step : {-pitch,0}) {
                        auto strided = [&](int k, float *out) {
                            impl[k](x.data(),8L-4L*step*(n-1),{4L*step,4},out,4,{4,4},c,n,0,nullptr);
                        };
                        std::fill(z.begin()+1,z.end()-1, NAN);
                        strided(0,y.data());
                        strided(2,z.data());
                        if (memcmp(y.data(),z.data(),z.size()*sizeof(float))) return 10;
                        stress += n;
                    }
                }
            }
        }
    }
    ep.parameters.MinMaxClip.f_min_value = -big;
    ep.parameters.MinMaxClip.f_max_value = big;
    const std::vector<int> channels{1,3,4,5,6,7,8,9,12,13,15,16,17,20,21,31,32,33,36,37,
                                    63,64,65,68,69,127,128,129,132,133,255,256,257,511,512,513,789,1024};
    const int order[6][3] = {{0,1,2},{1,2,0},{2,0,1},{0,2,1},{2,1,0},{1,0,2}};
    for (int c : channels) for (int n : {8,9,16,17,32,33,128,256,1024,2048}) {
        if (c!=16 && c!=17 && c!=32 && c!=33 && c!=64 && c!=128 && c!=1024 && n!=128) continue;
        std::vector<float> x(n*c), y(n), z(n);
        for (auto &v:x) v = (int(rng()%201)-100)/128.f;
        const std::array<int64_t,2> si{4L*c,4}, so{4,4};
        auto call = [&](const auto &fn,float *out) { fn(x.data(),0,si,out,0,so,c,n,0,&ep); };
        call(ref,z.data());
        for (const auto &fn:impl) {
            std::fill(y.begin(),y.end(),NAN);
            call(fn,y.data());
            if (memcmp(y.data(),z.data(),4*n)) return 6;
        }
        exact += n;
        const int reps=std::clamp(1500000/(n*std::max(cap,c)),2,2048);
        for (int i=0;i<12;++i) for (int k : order[i%6]) call(impl[k],y.data());
        for (int r=0;r<12;++r) {
            long elapsed[3];
            for (int k : order[r%6]) {
                const auto &fn=impl[k];
                long start=now_ns();
                for (int j=0;j<reps;++j) call(fn,y.data());
                elapsed[k]=now_ns()-start;
                if (sched_getcpu()!=cpu || elapsed[k]<=0) return 7;
            }
            printf("%s,%d,%d,%d,%d,%d,%d,%ld,%ld,%ld\n",name,cpu,cap,c,n,r,reps,
                   elapsed[0],elapsed[1],elapsed[2]);
        }
    }
    fprintf(stderr,"%s core=%d capacity=%d PASS upstream_bits=%ld overlap=%ld scalar_bits=%ld\n",
            name,cpu,cap,stress,overlap,exact);
    return 0;
}
void worker(spert::Context*,int* status){*status=test("A100");}
int main(){
    puts("device,cpu,capacity,c,n,round,reps,base_ns,previous_ns,new_ns");
    int result=test("X100");
    if(result) return result;
    auto backend=spert::default_backend();
    if(!backend.valid()) return 8;
    spert::Stream stream(backend,1u);
    if(!stream.valid() || stream.core_count()!=1) return 9;
    result=10;
    auto f=stream.launch(spert::Grid{1},&worker,&result);
    return f.valid() && f.sync()==spert::Status::Ok ? result : 11;
}
