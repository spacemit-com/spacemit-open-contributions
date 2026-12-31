// ep_bench model cpu|ep threads warmup iters out_prefix strict(0|1) input.bin...   (float32 inputs)
// Runs every input once and dumps its outputs, then times `iters` runs of the first input.
#include "onnxruntime_ep_spacemit_env.h"
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <unordered_map>
#include <vector>
int main(int argc, char ** v) try {
    if (argc < 9) return 2;
    using Clock = std::chrono::steady_clock;
    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    const bool ep = std::string(v[2]) == "ep";
    Ort::Env env(ORT_LOGGING_LEVEL_ERROR, "ep_bench");
    Ort::SessionOptions so;
    so.SetIntraOpNumThreads(ep ? 1 : atoi(v[3])).SetInterOpNumThreads(1);
    if (atoi(v[7])) so.AddConfigEntry("session.disable_cpu_ep_fallback", "1");
    if (ep) {
        std::unordered_map<std::string, std::string> attrs{ { "SPACEMIT_EP_IMPL_BACKEND", "default" }, { "SPACEMIT_EP_INTRA_THREAD_NUM", v[3] } };
        spacemit::RegisterSpacemiTEpLibrary(env);
        spacemit::AppendSpacemiTEpToSessionOptions(env, so, attrs);
    }
    auto t0 = Clock::now();
    Ort::Session s(env, v[1], so);
    std::fprintf(stderr, "session_ms %.2f\n", ms(t0, Clock::now()));
    Ort::AllocatorWithDefaultOptions al;
    auto in = s.GetInputNameAllocated(0, al);
    std::vector<Ort::AllocatedStringPtr> hold; std::vector<const char *> out;
    for (size_t i = 0; i < s.GetOutputCount(); ++i) { hold.push_back(s.GetOutputNameAllocated(i, al)); out.push_back(hold.back().get()); }
    auto shape = s.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    const char * iname = in.get();
    std::vector<std::vector<float>> data; std::vector<Ort::Value> val;
    for (int a = 8; a < argc; ++a) {
        std::ifstream f(v[a], std::ios::binary); std::vector<char> b((std::istreambuf_iterator<char>(f)), {});
        data.emplace_back(reinterpret_cast<float *>(b.data()), reinterpret_cast<float *>(b.data() + b.size()));
    }
    for (auto & d : data) val.push_back(Ort::Value::CreateTensor<float>(mem, d.data(), d.size(), shape.data(), shape.size()));
    for (size_t i = 0; i < val.size(); ++i) {
        auto r = s.Run(Ort::RunOptions{}, &iname, &val[i], 1, out.data(), out.size());
        for (size_t j = 0; j < r.size(); ++j) {
            std::ofstream f(std::string(v[6]) + "." + std::to_string(i) + "." + std::to_string(j) + ".bin", std::ios::binary);
            f.write(reinterpret_cast<const char *>(r[j].GetTensorData<float>()), r[j].GetTensorTypeAndShapeInfo().GetElementCount() * 4);
        }
    }
    for (int i = -atoi(v[4]); i < atoi(v[5]); ++i) {
        auto a = Clock::now();
        auto r = s.Run(Ort::RunOptions{}, &iname, &val[0], 1, out.data(), out.size());
        auto b = Clock::now();
        if (i >= 0) std::printf("%d,%.4f\n", i, ms(a, b));
    }
    return 0;
} catch (const std::exception & e) { std::fprintf(stderr, "ERROR %s\n", e.what()); return 1; }
